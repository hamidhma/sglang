"""The rice wire format of returned indexer top-k (indexer_rice, indexer_topk_codec)."""

import unittest
from unittest import mock

import numpy as np

from sglang.srt.state_capturer import indexer_rice
from sglang.srt.state_capturer import indexer_topk_codec as codec
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

LAYERS, TOPK = 3, 16
DSA_RATIO, DSV4_RATIO = 1, 4


def _rows(num_tokens: int, ratio: int, seed: int = 0) -> np.ndarray:
    """Rows of the count rule: token p picks min(TOPK, (p + 1) // ratio) distinct ids."""
    rng = np.random.default_rng(seed)
    rows = np.full((num_tokens, LAYERS, TOPK), -1, np.int32)
    for p in range(num_tokens):
        n_blocks = (p + 1) // ratio
        n = min(TOPK, n_blocks)
        for layer in range(LAYERS):
            rows[p, layer, :n] = rng.choice(n_blocks, n, replace=False)
    return rows


def _related_rows(
    start: int, num_tokens: int, seed: int = 0, layers: int = 5
) -> np.ndarray:
    """DSv4 count-rule rows whose layers share most ids with the layer below, as live
    rows do, so layers are coded against each other; ids unsorted."""
    rng = np.random.default_rng(seed)
    out = np.full((num_tokens, layers, TOPK), -1, np.int32)
    for t in range(num_tokens):
        N = (start + t + 1) // DSV4_RATIO
        n = min(TOPK, N)
        cur = rng.choice(N, n, replace=False) if n else np.zeros(0, np.int64)
        for layer in range(layers):
            if 0 < n < N and layer:
                k = rng.integers(0, n + 1)
                outside = np.setdiff1d(np.arange(N), cur)
                swap = rng.choice(outside, min(k, len(outside)), replace=False)
                cur = np.concatenate([cur[len(swap) :], swap])
            out[t, layer, :n] = rng.permutation(cur)
    return out


def _encoder(ratio: int) -> codec.IndexerTopkEncoder:
    return codec.IndexerTopkEncoder(encoding=codec.RICE, block_ratio=ratio)


class TestIndexerRice(CustomTestCase):
    def test_round_trip_keeps_each_row_as_its_set_of_ids(self):
        """Every layout decodes to the sorted rows, and the parallel kernels write
        the serial kernels' bytes (the engine encodes serially, offline tools in parallel)."""
        for refs, start, group_starts in [
            (1, 0, None),
            (4, 37, (2,)),
            (1, 300, (1, 3, 4)),
            (4, 300, None),
        ]:
            with self.subTest(refs=refs, start=start, group_starts=group_starts):
                rows = _related_rows(start, 200, seed=start)
                kw = dict(ratio=DSV4_RATIO, refs=refs, group_starts=group_starts)
                blob = indexer_rice.encode(rows, start, **kw)
                want = indexer_rice.sorted_rows(rows)
                for parallel in (True, False):
                    np.testing.assert_array_equal(
                        indexer_rice.decode(blob, parallel=parallel), want
                    )
                np.testing.assert_array_equal(
                    indexer_rice.encode(rows, start, parallel=True, **kw), blob
                )
                info = indexer_rice.parse(blob)
                self.assertEqual(
                    (info.num_tokens, info.start, info.num_layers, info.topk),
                    (200, start, 5, TOPK),
                )

    def test_a_layer_or_token_range_decodes_without_the_rest(self):
        """A pipeline stage decodes only its layers, and a micro batch only its tokens."""
        rows = _related_rows(50, 120, seed=3)
        for group_starts in (None, (2,), (1, 3, 4)):
            blob = indexer_rice.encode(
                rows, 50, ratio=DSV4_RATIO, group_starts=group_starts
            )
            for layers in [(0, 5), (2, 5), (3, 5), (1, 4), (4, 5), (2, 2)]:
                for tokens in [(0, 120), (33, 90), (119, 120)]:
                    with self.subTest(group_starts=group_starts, l=layers, t=tokens):
                        np.testing.assert_array_equal(
                            indexer_rice.decode(blob, layers=layers, tokens=tokens),
                            indexer_rice.sorted_rows(rows)[
                                tokens[0] : tokens[1], layers[0] : layers[1]
                            ],
                        )

    def test_padding_tokens_cost_no_bytes_and_decode_as_all_minus_one(self):
        """Tokens no forward ran (e.g. tool output) are all -1 although they see blocks;
        tokens before the first block are all -1 too, but they are real rows."""
        rows = _related_rows(0, 80, seed=7)
        rows[[5, 6, 40, 79]] = -1
        for group_starts in (None, (3,)):
            blob = indexer_rice.encode(
                rows, 0, ratio=DSV4_RATIO, group_starts=group_starts
            )
            np.testing.assert_array_equal(
                indexer_rice.decode(blob), indexer_rice.sorted_rows(rows)
            )
            info = indexer_rice.parse(blob)
            lens = np.frombuffer(blob, "<u2", count=80, offset=info.lens_offsets[0])
            self.assertEqual(
                set(np.nonzero(lens == indexer_rice.PAD)[0]), {5, 6, 40, 79}
            )

    def test_rows_breaking_the_count_rule_are_refused(self):
        """The set size is not stored, so a row one id short must not encode."""
        rows = _related_rows(200, 4)
        rows[2, 1, -1] = -1
        with self.assertRaisesRegex(ValueError, "count rule"):
            indexer_rice.encode(rows, 200, ratio=DSV4_RATIO)
        rows = _related_rows(200, 4)
        rows[2, 0] = -1  # one empty layer is not a padding token
        with self.assertRaisesRegex(ValueError, "count rule"):
            indexer_rice.encode(rows, 200, ratio=DSV4_RATIO)

    def test_token_slices_and_appended_padding_are_byte_exact(self):
        """A client slices a blob per sample and pads it per turn without re-encoding:
        the results must be the blobs a one-shot encode writes."""
        rows = _related_rows(20, 150, seed=9)
        for group_starts in (None, (2,)):
            kw = dict(ratio=DSV4_RATIO, group_starts=group_starts)
            whole = indexer_rice.encode(rows, 20, **kw)
            np.testing.assert_array_equal(
                indexer_rice.slice_tokens(whole, 30, 100),
                indexer_rice.encode(rows[30:100], 50, **kw),
            )
            np.testing.assert_array_equal(
                indexer_rice.slice_tokens(whole, 7, 7),
                indexer_rice.encode(rows[7:7], 27, **kw),
            )
            padded = rows.copy()
            padded[100:] = -1
            np.testing.assert_array_equal(
                indexer_rice.append_padding(
                    indexer_rice.encode(rows[:100], 20, **kw), 50
                ),
                indexer_rice.encode(padded, 20, **kw),
            )

    def test_groups_keep_unrelated_layers_under_the_token_size_limit(self):
        """DeepSeek V3.2's 61 layers x 2048 ids pass 64 KiB per token when layers share few
        ids; a refused token would send the whole request as int32."""
        num_ids, layers, topk = 100_000, 61, 2048
        rng = np.random.default_rng(0)
        rows = np.stack(
            [rng.choice(num_ids, topk, replace=False) for _ in range(layers)]
        ).astype(np.int32)[None]
        kw = dict(start=num_ids - 1, ratio=DSA_RATIO)
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            indexer_rice.encode(rows, **kw)

        starts = indexer_rice.group_starts_within_limit(
            num_layers=layers, topk=topk, num_ids=num_ids
        )
        blob = indexer_rice.encode(rows, group_starts=starts, **kw)
        np.testing.assert_array_equal(
            indexer_rice.decode(blob), indexer_rice.sorted_rows(rows)
        )


class TestIndexerTopkCodec(CustomTestCase):
    def test_rice_split_into_jobs_decodes_to_the_sorted_rows(self):
        """Jobs encode token ranges apart; the joined blob must hold every row once, in order.
        DSA rows (ratio 1) must stay rice: a ratio fixed to DSv4's 4 sent them as int32."""
        for ratio in (DSA_RATIO, DSV4_RATIO):
            with self.subTest(ratio=ratio):
                rows = _rows(2 * codec._ROWS_PER_JOB + 37, ratio)
                payload = _encoder(ratio).encode(rows)
                self.assertEqual(codec.payload_format(payload), codec.RICE)
                np.testing.assert_array_equal(
                    codec.decode_indexer_topk(payload).reshape(rows.shape),
                    indexer_rice.sorted_rows(rows),
                )

    def test_the_encoder_splits_layers_that_would_pass_the_token_size_limit(self):
        """With a limit below three layers' bytes the request must still go out as rice."""
        rows = _rows(1000, DSA_RATIO)
        with mock.patch.object(indexer_rice, "_MAX_TOKEN_BYTES", 40):
            with self.assertRaisesRegex(ValueError, "64 KiB"):
                indexer_rice.encode(rows, 0, ratio=DSA_RATIO)
            payload = _encoder(DSA_RATIO).encode(rows)
        self.assertEqual(codec.payload_format(payload), codec.RICE)
        np.testing.assert_array_equal(
            codec.decode_indexer_topk(payload).reshape(rows.shape),
            indexer_rice.sorted_rows(rows),
        )

    def test_rows_rice_refuses_fall_back_to_base64_int32(self):
        """A request whose rows break the count rule still gets its exact rows, as int32."""
        rows = _rows(64, DSV4_RATIO)
        rows[40, 1, 0] = -1
        payload = _encoder(DSV4_RATIO).encode(rows)
        self.assertEqual(codec.payload_format(payload), codec.BASE64_INT32)
        np.testing.assert_array_equal(
            codec.decode_indexer_topk(payload).reshape(rows.shape), rows
        )


if __name__ == "__main__":
    unittest.main()
