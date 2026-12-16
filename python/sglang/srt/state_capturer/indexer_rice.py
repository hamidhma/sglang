"""Token-independent encoding of indexer top-k rows (``indexer-rice-v2``).

Rows are [T, L, K] int32: for each token, each of L indexer layers, up to K picked
ids, -1 padded. Ids are coded as a set: their order is not kept.

No token refers to another token, so any token range decodes on its own. Within a
token, layers are split into contiguous **layer groups**. A group's first layer is
coded alone; each later layer is coded as the change from the layer below (refs = 1),
or from the cheapest of "alone" and the ``refs`` layers below it, all inside the group.
So one group decodes without the others: a pipeline stage decodes only its layers.

The set size is not stored: a token at position p sees N = (p + 1) // ratio ids
and picks min(K, N) distinct ids below N (the "count rule"). The encoder refuses rows
that break it, except **padding tokens**: tokens whose every id is -1 although N > 0
(e.g. tool-output tokens that no forward ran). They cost no data bytes and decode
as all -1.

Per token, per layer l of a group (local index; ids sorted ascending):
  choice  refs == 1: none (first layer alone, others vs l - 1); else
          ceil(log2(1 + min(refs, l))) bits: 0 = alone, c = vs layer l - c
  alone   nothing if n == N; else a 4-bit k and the Rice-coded gaps
          (id - prev - 1) of the set, or of its complement in [0, N) when 2n > N
  vs ref  1 mode bit: 0 = n-bit drop mask over the reference's slots,
          1 = Elias-gamma(d + 1) [+ 4-bit k + Rice gaps of the drop positions];
          then, if d > 0, a 4-bit k and the Rice gaps of the adds' ranks among
          ids not in the reference (adds always equal drops)
Bits are LSB first; each token of each group is padded to a whole byte.

Blob layout (1-D uint8, little endian)::

    header    <4sBBBBHHIIH: magic b"IXRC", version 2, refs, ratio, flags (0),
              num_layers L, topk K, num_tokens T, start (position of token 0),
              num_groups G
    bounds    uint16[G + 1]: first layer of each group, then L
    sizes     uint64[G]: data bytes of each group
    G times:  lens uint16[T] (bytes per token; 0xFFFF = padding token), data
"""

from __future__ import annotations

import math
import struct
from typing import Optional, Sequence

import msgspec
import numpy as np

from sglang.srt.state_capturer import indexer_rice_kernels as kernels

FORMAT = "indexer-rice-v2"
MAGIC = b"IXRC"
VERSION = 2
_HEADER = struct.Struct("<4sBBBBHHIIH")
# lens value of a padding token
PAD = 0xFFFF
_MAX_TOKEN_BYTES = 0xFFFE

Groups = tuple[tuple[int, int], ...]


# ---------------------------------------------------------------- groups
def _layer_groups(num_layers: int, group_starts: Optional[Sequence[int]]) -> Groups:
    """Groups [(first, end), ...] from the first layer of each group (0 is implied)."""
    if num_layers < 1:
        raise ValueError("indexer-rice needs at least one layer")
    starts = sorted({0, *(int(s) for s in (group_starts or ()))})
    if starts[-1] >= num_layers:
        raise ValueError(
            f"group start {starts[-1]} is not below num_layers {num_layers}"
        )
    if starts[0] < 0:
        raise ValueError("group starts must be >= 0")
    return tuple(zip(starts, starts[1:] + [num_layers]))


def group_starts_within_limit(
    *, num_layers: int, topk: int, num_ids: int
) -> tuple[int, ...]:
    """Group starts under which no token of rows picking among at most ``num_ids`` ids
    can pass the 64 KiB a token may take in one group.

    A layer takes most when none of its n ids are in the layer below: an n-bit drop mask,
    then the gaps of m = min(n, N - n) adds that sum to at most N - n, which Rice codes in
    under m * (3 + log2((N - n) / m)) bits. 64 bits cover the mode bit and 4-bit k's.
    """
    n = min(topk, num_ids)
    m = min(n, num_ids - n)
    gap_bits = m * (3 + math.log2((num_ids - n) / m)) if m else 0
    layers = int(_MAX_TOKEN_BYTES * 8 / (n + gap_bits + 64))
    return tuple(range(0, num_layers, max(1, layers)))


# ---------------------------------------------------------------- parse
class Info(msgspec.Struct, frozen=True):
    """A blob's header and section offsets (read without decoding)."""

    refs: int
    ratio: int
    num_layers: int
    topk: int
    num_tokens: int
    start: int
    groups: Groups
    lens_offsets: tuple[int, ...]
    data_offsets: tuple[int, ...]
    data_bytes: tuple[int, ...]
    nbytes: int

    @property
    def end(self) -> int:
        """Position after the last token."""
        return self.start + self.num_tokens

    @property
    def group_starts(self) -> tuple[int, ...]:
        return tuple(g[0] for g in self.groups)


def _as_u8(blob) -> np.ndarray:
    if isinstance(blob, np.ndarray):
        return np.ascontiguousarray(blob).view(np.uint8).reshape(-1)
    return np.frombuffer(blob, np.uint8)


def parse(blob) -> Info:
    b = _as_u8(blob)
    if len(b) < _HEADER.size or bytes(b[:4]) != MAGIC:
        raise ValueError("not an indexer-rice blob")
    _, version, refs, ratio, _, L, K, T, start, G = _HEADER.unpack_from(b)
    if version != VERSION:
        raise ValueError(f"unknown indexer-rice version {version}")
    off = _HEADER.size
    bounds = struct.unpack_from(f"<{G + 1}H", b, off)
    off += 2 * (G + 1)
    sizes = struct.unpack_from(f"<{G}Q", b, off)
    off += 8 * G
    if (
        G < 1
        or bounds[0] != 0
        or bounds[-1] != L
        or any(x >= y for x, y in zip(bounds, bounds[1:]))
    ):
        raise ValueError(f"bad indexer-rice layer groups {bounds} for {L} layers")
    lens_offsets, data_offsets = [], []
    for g in range(G):
        lens_offsets.append(off)
        data_offsets.append(off + 2 * T)
        off += 2 * T + sizes[g]
    if off != len(b):
        raise ValueError(f"indexer-rice blob is {len(b)} bytes, its header says {off}")
    return Info(
        refs=refs,
        ratio=ratio,
        num_layers=L,
        topk=K,
        num_tokens=T,
        start=start,
        groups=tuple(zip(bounds, bounds[1:])),
        lens_offsets=tuple(lens_offsets),
        data_offsets=tuple(data_offsets),
        data_bytes=tuple(sizes),
        nbytes=len(b),
    )


def _lens(b: np.ndarray, info: Info, g: int) -> np.ndarray:
    return np.frombuffer(
        b, "<u2", count=info.num_tokens, offset=info.lens_offsets[g]
    ).astype(np.int64)


def _pad_offsets(info: Info, lens: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
    """(padding-token mask, byte offset of each token in the group's data, T + 1)."""
    pad = lens == PAD
    offs = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(np.where(pad, 0, lens), out=offs[1:])
    if offs[-1] != info.data_bytes[g]:
        raise ValueError(
            f"indexer-rice group {g}: lens sum to {offs[-1]}, "
            f"data has {info.data_bytes[g]} bytes"
        )
    return pad, offs


# ---------------------------------------------------------------- write
def _write_blob(
    *,
    refs: int,
    ratio: int,
    num_layers: int,
    topk: int,
    start: int,
    groups: Groups,
    lens: Sequence[np.ndarray],
    data: Sequence[np.ndarray],
) -> np.ndarray:
    T = len(lens[0])
    G = len(groups)
    head = (
        _HEADER.pack(MAGIC, VERSION, refs, ratio, 0, num_layers, topk, T, start, G)
        + struct.pack(f"<{G + 1}H", *[g[0] for g in groups], num_layers)
        + struct.pack(f"<{G}Q", *[len(d) for d in data])
    )
    parts = [np.frombuffer(head, np.uint8)]
    for ln, d in zip(lens, data, strict=True):
        assert len(ln) == T
        parts += [np.asarray(ln, "<u2").view(np.uint8), np.asarray(d, np.uint8)]
    return np.concatenate(parts)


class Chunk(msgspec.Struct, frozen=True):
    """Consecutive encoded tokens, not yet in a blob (see ``pack``)."""

    start: int
    num_layers: int
    topk: int
    refs: int
    ratio: int
    groups: Groups
    # per group: uint16 [T], PAD for padding tokens
    lens: tuple[np.ndarray, ...]
    # per group: uint8
    data: tuple[np.ndarray, ...]

    @property
    def num_tokens(self) -> int:
        return len(self.lens[0])


def sorted_rows(rows: np.ndarray) -> np.ndarray:
    """Canonical form, as decoded: each row's ids sorted ascending, -1 padded."""
    big = np.iinfo(np.int32).max
    s = np.sort(np.where(rows >= 0, rows, big), axis=-1)
    return np.ascontiguousarray(np.where(s == big, -1, s).astype(np.int32))


def _padding_mask(rows: np.ndarray, start: int, ratio: int) -> np.ndarray:
    """Tokens that are padding: every id -1 although the count rule wants picks."""
    T = rows.shape[0]
    N = (np.arange(start, start + T) + 1) // ratio
    cand = (rows[:, 0, :] < 0).all(axis=1) & (N > 0)
    if cand.any():
        idx = np.nonzero(cand)[0]
        cand[idx] = (rows[idx] < 0).all(axis=(1, 2))
    return cand


def encode_chunk(
    rows: np.ndarray,
    start: int,
    *,
    ratio: int,
    refs: int = 1,
    group_starts: Optional[Sequence[int]] = None,
    parallel: bool = False,
) -> Chunk:
    """Encode rows [T, L, K] (ids in any order, -1 padded) for positions start..start+T-1.

    ``parallel`` uses all cores and must not run from several threads at once; the
    serial kernels release the GIL, so several threads may encode at once.
    """
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    if rows.ndim != 3:
        raise ValueError("indexer rows must be [tokens, layers, topk]")
    T, L, K = rows.shape
    groups = _layer_groups(L, group_starts)
    if parallel:
        sort_check, plan_fn, write_fn = (
            kernels.sort_check_par,
            kernels.plan_par,
            kernels.write_par,
        )
    else:
        sort_check, plan_fn, write_fn = (
            kernels.sort_check_ser,
            kernels.plan_ser,
            kernels.write_ser,
        )
    pos = np.arange(start, start + T, dtype=np.int64)
    pad = _padding_mask(rows, start, ratio)
    if pad.any():
        rows, pos = np.ascontiguousarray(rows[~pad]), pos[~pad]
    s, bad = sort_check(rows, pos, ratio)
    if bad.any():
        p = int(pos[np.argmax(bad)])
        raise ValueError(
            f"indexer row at position {p} breaks the indexer-rice count rule "
            f"(min(topk, (pos + 1) // {ratio}) distinct ids below (pos + 1) // {ratio})"
        )
    lens, data = [], []
    for gb, ge in groups:
        sub = s if (gb, ge) == (0, L) else np.ascontiguousarray(s[:, gb:ge])
        plan, nbytes = plan_fn(sub, pos, refs, ratio)
        if len(nbytes) and nbytes.max() > _MAX_TOKEN_BYTES:
            raise ValueError("indexer-rice: one token needs more than 64 KiB")
        offs = np.zeros(len(nbytes) + 1, np.int64)
        np.cumsum(nbytes, out=offs[1:])
        buf = np.zeros(int(offs[-1]), np.uint8)
        if write_fn(sub, pos, refs, ratio, plan, offs, buf).any():
            raise RuntimeError("indexer-rice: planned and written sizes differ")
        ln = np.full(T, PAD, np.uint16)
        ln[~pad] = nbytes
        lens.append(ln)
        data.append(buf)
    return Chunk(
        start=start,
        num_layers=L,
        topk=K,
        refs=refs,
        ratio=ratio,
        groups=groups,
        lens=tuple(lens),
        data=tuple(data),
    )


def pack(chunks: Sequence[Chunk]) -> np.ndarray:
    """Join consecutive chunks into one blob."""
    if not chunks:
        raise ValueError("nothing to pack")
    c0 = chunks[0]
    layout = (c0.num_layers, c0.topk, c0.refs, c0.ratio, c0.groups)
    pos = c0.start
    for c in chunks:
        if (c.num_layers, c.topk, c.refs, c.ratio, c.groups) != layout:
            raise ValueError("indexer-rice chunks differ in layout")
        if c.start != pos:
            raise ValueError(f"indexer-rice chunk starts at {c.start}, expected {pos}")
        pos += c.num_tokens
    G = len(c0.groups)
    return _write_blob(
        refs=c0.refs,
        ratio=c0.ratio,
        num_layers=c0.num_layers,
        topk=c0.topk,
        start=c0.start,
        groups=c0.groups,
        lens=[np.concatenate([c.lens[g] for c in chunks]) for g in range(G)],
        data=[np.concatenate([c.data[g] for c in chunks]) for g in range(G)],
    )


def encode(
    rows: np.ndarray,
    start: int,
    *,
    ratio: int,
    refs: int = 1,
    group_starts: Optional[Sequence[int]] = None,
    parallel: bool = False,
) -> np.ndarray:
    chunk = encode_chunk(
        rows,
        start,
        ratio=ratio,
        refs=refs,
        group_starts=group_starts,
        parallel=parallel,
    )
    return pack([chunk])


def _padding(start: int, num_tokens: int, *, like: Info) -> np.ndarray:
    """A blob of ``num_tokens`` padding tokens (decode as all -1) in ``like``'s layout."""
    return _write_blob(
        refs=like.refs,
        ratio=like.ratio,
        num_layers=like.num_layers,
        topk=like.topk,
        start=start,
        groups=like.groups,
        lens=[np.full(num_tokens, PAD, np.uint16)] * len(like.groups),
        data=[np.zeros(0, np.uint8)] * len(like.groups),
    )


# ---------------------------------------------------------------- token ranges
def slice_tokens(blob, t0: int, t1: int) -> np.ndarray:
    """Tokens [t0, t1) as their own blob (byte copies, no re-encoding)."""
    b = _as_u8(blob)
    info = parse(b)
    if not 0 <= t0 <= t1 <= info.num_tokens:
        raise ValueError(f"token range [{t0}, {t1}) outside 0..{info.num_tokens}")
    lens, data = [], []
    for g in range(len(info.groups)):
        ln = _lens(b, info, g)
        _, offs = _pad_offsets(info, ln, g)
        d0 = info.data_offsets[g]
        lens.append(ln[t0:t1])
        data.append(b[d0 + offs[t0] : d0 + offs[t1]])
    return _write_blob(
        refs=info.refs,
        ratio=info.ratio,
        num_layers=info.num_layers,
        topk=info.topk,
        start=info.start + t0,
        groups=info.groups,
        lens=lens,
        data=data,
    )


def _concat(blobs: Sequence[np.ndarray]) -> np.ndarray:
    """Join blobs of consecutive token ranges and the same layout."""
    parts = [_as_u8(x) for x in blobs]
    infos = [parse(p) for p in parts]
    i0 = infos[0]
    layout = (i0.refs, i0.ratio, i0.num_layers, i0.topk, i0.groups)
    pos = i0.start
    for i in infos:
        if (i.refs, i.ratio, i.num_layers, i.topk, i.groups) != layout:
            raise ValueError("indexer-rice blobs differ in layout")
        if i.start != pos:
            raise ValueError(f"indexer-rice blob starts at {i.start}, expected {pos}")
        pos = i.end
    lens, data = [], []
    for g in range(len(i0.groups)):
        lens.append(np.concatenate([_lens(p, i, g) for p, i in zip(parts, infos)]))
        data.append(
            np.concatenate(
                [
                    p[i.data_offsets[g] : i.data_offsets[g] + i.data_bytes[g]]
                    for p, i in zip(parts, infos)
                ]
            )
        )
    return _write_blob(
        refs=i0.refs,
        ratio=i0.ratio,
        num_layers=i0.num_layers,
        topk=i0.topk,
        start=i0.start,
        groups=i0.groups,
        lens=lens,
        data=data,
    )


def append_padding(blob, num_tokens: int) -> np.ndarray:
    """``blob`` followed by ``num_tokens`` padding tokens."""
    info = parse(blob)
    return _concat([_as_u8(blob), _padding(info.end, num_tokens, like=info)])


# ---------------------------------------------------------------- decode
def decode(
    blob,
    *,
    layers: Optional[tuple[int, int]] = None,
    tokens: Optional[tuple[int, int]] = None,
    parallel: bool = False,
) -> np.ndarray:
    """Rows [t1 - t0, l1 - l0, K] int32 of the ``[start, end)`` ``layers`` and
    ``tokens`` ranges (default: all), ids sorted ascending, -1 padded.

    Only the groups that overlap ``layers`` are read. ``parallel`` uses all cores
    and must not run from several threads at once.
    """
    b = _as_u8(blob)
    info = parse(b)
    L, K, T = info.num_layers, info.topk, info.num_tokens
    l0, l1 = layers if layers is not None else (0, L)
    t0, t1 = tokens if tokens is not None else (0, T)
    if not (0 <= l0 <= l1 <= L and 0 <= t0 <= t1 <= T):
        raise ValueError(
            f"range layers [{l0}, {l1}) tokens [{t0}, {t1}) "
            f"outside {L} layers, {T} tokens"
        )
    out = np.empty((t1 - t0, l1 - l0, K), np.int32)
    if t1 == t0 or l1 == l0:
        return out
    fn = kernels.decode_par if parallel else kernels.decode_ser
    for g, (gb, ge) in enumerate(info.groups):
        if ge <= l0 or gb >= l1:
            continue
        hi = min(ge, l1)
        pad, offs = _pad_offsets(info, _lens(b, info, g), g)
        d0 = info.data_offsets[g] + offs[t0]
        n = offs[t1] - offs[t0]
        # 8 bytes of slack for the bit reader
        data = np.zeros(n + 8, np.uint8)
        data[:n] = b[d0 : d0 + n]
        args = (data, offs[t0 : t1 + 1] - offs[t0], pad[t0:t1])
        if gb >= l0:
            # the group's first layer is wanted: decode in place
            fn(*args, out[:, gb - l0 : hi - l0], info.start + t0, info.ratio, info.refs)
        else:
            # the range starts inside the group: decode from its first layer
            tmp = np.empty((t1 - t0, hi - gb, K), np.int32)
            fn(*args, tmp, info.start + t0, info.ratio, info.refs)
            out[:, : hi - l0] = tmp[:, l0 - gb :]
    return out
