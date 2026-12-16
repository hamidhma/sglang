"""The wire formats of returned indexer top-k (``meta_info["indexer_topk"]``).

``--indexer-topk-encoding base64_int32`` (default): base64 of the int32 rows
``[num_tokens, num_indexer_layers, index_topk]`` in capture order. ``rice``: base64 of
an ``indexer-rice-v2`` blob (``indexer_rice``): each row's ids as a sorted set (replay
needs only the set), every token coded alone, so a reader can decode any token or
layer range. ``meta_info["indexer_topk_format"]`` names the format of each response;
a request whose rows ``indexer_rice`` refuses falls back to ``base64_int32``.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Union

import numpy as np
import pybase64
import torch

from sglang.srt.state_capturer import indexer_rice

logger = logging.getLogger(__name__)

BASE64_INT32 = "base64_int32"
RICE = "rice"

# base64 of the blob's magic b"IXRC". A base64 int32 payload starts with token 0's
# first id, 0 or -1 by the count rule (one block or none); only corrupt rows could
# start with the magic, and then the rice reader rejects the payload.
_RICE_B64_PREFIX = "SVhSQw"
# Rows per encode job: tokens are independent, so a request splits into jobs.
# Arbitrary; large enough that a job's start-up cost is negligible.
_ROWS_PER_JOB = 512
# The detokenizer encodes on this many threads (the kernels release the GIL).
# Arbitrary; picked to leave the GB10's other cores to the scheduler.
_ENCODE_THREADS = 4


def payload_format(payload: str) -> str:
    return RICE if payload.startswith(_RICE_B64_PREFIX) else BASE64_INT32


class IndexerTopkEncoder:
    """Encodes per-request rows; built once per process that serializes responses."""

    def __init__(self, encoding: str = BASE64_INT32, block_ratio: int = 0):
        # block_ratio: a token at position p picks among (p + 1) // block_ratio ids;
        # rice codes only rows that keep this count rule.
        self._rice = encoding == RICE
        self._pool = None
        self._block_ratio = block_ratio
        if self._rice:
            if block_ratio <= 0:
                raise ValueError("rice indexer top-k encoding needs block_ratio > 0")
            self._pool = ThreadPoolExecutor(
                max_workers=_ENCODE_THREADS, thread_name_prefix="indexer-rice"
            )
            # Compile the numba encoder now: without this the first request pays it.
            self._encode_rice(
                _count_rule_rows(num_tokens=block_ratio, ratio=block_ratio)
            )

    def encode(self, rows: Union[np.ndarray, torch.Tensor]) -> str:
        """Encode one request's rows for tokens ``0..num_tokens-1``."""
        if isinstance(rows, torch.Tensor):
            rows = rows.numpy()
        if self._rice:
            try:
                return pybase64.b64encode_as_string(self._encode_rice(rows))
            except ValueError as exc:
                logger.warning(
                    "indexer-rice refused %d rows, sending base64_int32: %s",
                    len(rows),
                    exc,
                )
        return pybase64.b64encode_as_string(np.ascontiguousarray(rows, dtype=np.int32))

    def encode_per_request(
        self, rows_list: Optional[List[Optional[Union[np.ndarray, torch.Tensor]]]]
    ) -> Optional[List[Optional[str]]]:
        if rows_list is None:
            return None
        return [self.encode(rows) if rows is not None else None for rows in rows_list]

    def _encode_rice(self, rows: np.ndarray) -> np.ndarray:
        num_tokens, num_layers, topk = rows.shape
        ratio = self._block_ratio
        # Every job of a request must use the same layer groups. DSv4 rows fit in one.
        group_starts = indexer_rice.group_starts_within_limit(
            num_layers=num_layers, topk=topk, num_ids=num_tokens // ratio
        )
        jobs = [
            self._pool.submit(
                indexer_rice.encode_chunk,
                rows[s : s + _ROWS_PER_JOB],
                s,
                ratio=ratio,
                group_starts=group_starts,
            )
            for s in range(0, num_tokens, _ROWS_PER_JOB)
        ]
        if not jobs:
            return indexer_rice.encode(rows, 0, ratio=ratio, group_starts=group_starts)
        return indexer_rice.pack([job.result() for job in jobs])


def _count_rule_rows(*, num_tokens: int, ratio: int) -> np.ndarray:
    """[num_tokens, 2, 1] rows that keep the count rule: id 0 once a token sees a block."""
    rows = np.full((num_tokens, 2, 1), -1, dtype=np.int32)
    rows[ratio - 1 :, :, 0] = 0
    return rows


def decode_indexer_topk(payload: str) -> np.ndarray:
    """Flat int32 ids of either format; reshape to ``(-1, num_layers, index_topk)``."""
    data = pybase64.b64decode(payload.encode("utf-8"))
    if payload_format(payload) == RICE:
        return indexer_rice.decode(np.frombuffer(data, np.uint8)).reshape(-1)
    return np.frombuffer(data, dtype=np.int32)
