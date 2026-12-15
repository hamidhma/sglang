"""Numba kernels of indexer_rice: bit I/O, the per-token encoder and decoder.

A kernel sees one layer group: rows [T, Lg, K] whose layer 0 is coded alone and
whose layer l > 0 is coded against layer l - c (c <= refs). ``indexer_rice`` owns
the container (groups, lengths, padding tokens) and documents the bit format.

Every driver exists twice: serial and GIL-free (safe from several threads at
once, for the engine's background encoders) and parallel (offline and trainer
decoding; parallel numba must not be called from several threads at once).
Each driver is its own Python function so that both versions cache on disk.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

KMAX = 14


# ---------------------------------------------------------------- bit I/O
# The writer, like the reader, keeps (p, acc, na) in locals.
@njit(inline="always", nogil=True, cache=True)
def _w(buf, p, acc, na, v, nb):  # nb <= 32
    acc |= v << na
    na += nb
    while na >= 8:
        buf[p] = acc & 255
        p += 1
        acc >>= 8
        na -= 8
    return p, acc, na


@njit(inline="always", nogil=True, cache=True)
def _unary_w(buf, p, acc, na, q):  # q ones, then a zero
    while q >= 31:
        p, acc, na = _w(buf, p, acc, na, 0x7FFFFFFF, 31)
        q -= 31
    return _w(buf, p, acc, na, (1 << q) - 1, q + 1)


@njit(inline="always", nogil=True, cache=True)
def _rice_w(buf, p, acc, na, g, k):
    p, acc, na = _unary_w(buf, p, acc, na, g >> k)
    if k:
        p, acc, na = _w(buf, p, acc, na, g & ((1 << k) - 1), k)
    return p, acc, na


@njit(inline="always", nogil=True, cache=True)
def _gamma_w(buf, p, acc, na, x):  # x >= 1: unary(b) + low b bits, b = floor(log2 x)
    b = 0
    while (x >> (b + 1)) > 0:
        b += 1
    p, acc, na = _unary_w(buf, p, acc, na, b)
    if b:
        p, acc, na = _w(buf, p, acc, na, x & ((1 << b) - 1), b)
    return p, acc, na


# trailing-ones count of a byte, for fast unary reads
_T1 = np.array(
    [next(i for i in range(9) if not (b >> i) & 1) for b in range(256)], np.int64
)


# The reader keeps (p, acc, na) in locals and returns them: an array-held state
# would make every bit read a memory round trip.
@njit(inline="always", nogil=True, cache=True)
def _rd(buf, p, acc, na, nb):  # nb <= 32; data has 8 bytes of slack
    if na < nb:
        while na <= 48:
            acc |= np.int64(buf[p]) << na
            p += 1
            na += 8
    return p, acc >> nb, na - nb, acc & ((1 << nb) - 1)


@njit(inline="always", nogil=True, cache=True)
def _rdu(buf, p, acc, na):  # unary: count ones up to the first zero
    q = 0
    while True:
        if na < 9:
            while na <= 48:
                acc |= np.int64(buf[p]) << na
                p += 1
                na += 8
        t = _T1[acc & 255]
        if t < 8:
            return p, acc >> (t + 1), na - t - 1, q + t
        acc >>= 8
        na -= 8
        q += 8


@njit(inline="always", nogil=True, cache=True)
def _rdrice(buf, p, acc, na, k):
    p, acc, na, q = _rdu(buf, p, acc, na)
    p, acc, na, r = _rd(buf, p, acc, na, k)
    return p, acc, na, (q << k) | r


# ---------------------------------------------------------------- costs
@njit(inline="always", nogil=True, cache=True)
def _gamma_bits(x):
    b = 0
    while (x >> (b + 1)) > 0:
        b += 1
    return 2 * b + 1


@njit(nogil=True, cache=True)
def _best_k(g, m):  # -> (k, bits incl. the 4-bit k); m == 0 -> (0, 0)
    if m == 0:
        return 0, 0
    s = 0
    for i in range(m):
        s += g[i]
    k0 = 0  # cost is convex in k with its minimum near log2(mean): try 3 values
    while k0 < KMAX and (m << (k0 + 1)) <= s:
        k0 += 1
    bk, best = 0, np.int64(1) << 60
    for k in range(max(0, k0 - 1), min(KMAX, k0 + 1) + 1):
        c = 0
        for i in range(m):
            c += (g[i] >> k) + 1 + k
        if c < best:
            best, bk = c, k
    return bk, best + 4


@njit(nogil=True, cache=True)
def _alone_gaps(ids, n, N, g):  # gaps of the sparser of set / complement
    m, prev = 0, -1
    if n >= N:
        return 0
    if 2 * n <= N:
        for i in range(n):
            g[m] = ids[i] - prev - 1
            prev = ids[i]
            m += 1
    else:
        j = 0
        for x in range(N):
            if j < n and ids[j] == x:
                j += 1
                continue
            g[m] = x - prev - 1
            prev = x
            m += 1
    return m


@njit(nogil=True, cache=True)
def _cross_gaps(ids, ref, n, gd, ga):  # drop-position gaps, add-rank gaps; returns d
    i = j = d = a = 0
    pd = pa = -1
    while i < n or j < n:
        if j >= n or (i < n and ids[i] < ref[j]):
            r = ids[i] - j
            ga[a] = r - pa - 1
            pa = r
            a += 1
            i += 1
        elif i >= n or ref[j] < ids[i]:
            gd[d] = j - pd - 1
            pd = j
            d += 1
            j += 1
        else:
            i += 1
            j += 1
    return d


@njit(inline="always", nogil=True, cache=True)
def _choice_bits(R, l):
    if R == 1:
        return 0
    opts = 1 + min(R, l)
    cb = 0
    while (1 << cb) < opts:
        cb += 1
    return cb


# ---------------------------------------------------------------- per-token work
@njit(inline="always", nogil=True, cache=True)
def _sort_check_row(rows, pos, ratio, out, bad, t):
    """Sort token t's ids, -1 pad; flag it if it breaks n = min(K, N), ids < N, no repeats."""
    T, L, K = rows.shape
    N = (pos[t] + 1) // ratio
    n = min(K, N)
    for l in range(L):
        c = 0
        for i in range(K):
            if rows[t, l, i] >= 0:
                out[t, l, c] = rows[t, l, i]
                c += 1
        out[t, l, :c].sort()
        for i in range(c, K):
            out[t, l, i] = -1
        if c != n or (c and out[t, l, c - 1] >= N):
            bad[t] = 1
        for i in range(1, c):
            if out[t, l, i] == out[t, l, i - 1]:
                bad[t] = 1


@njit(inline="always", nogil=True, cache=True)
def _plan_row(rows, pos, R, ratio, plan, nbytes, t):
    """Pick token t's per-layer options. plan[t, l] = (choice, mode, k_drop|k_alone, k_add)."""
    T, L, K = rows.shape
    gd = np.empty(K + 1, np.int64)
    ga = np.empty(K + 1, np.int64)
    N = (pos[t] + 1) // ratio
    n = min(K, N)
    bits = 0
    for l in range(L):
        if R == 1 and l > 0:  # forced reference: "alone" is not an option
            ka, ca = 0, np.int64(1) << 60
        else:
            m = _alone_gaps(rows[t, l], n, N, gd)
            ka, ca = _best_k(gd, m)
        bc, bmode, bk1, bk2, best = 0, 0, ka, 0, ca
        hi = (1 if R == 1 else min(R, l)) if l > 0 else 0
        for c in range(1, hi + 1):
            d = _cross_gaps(rows[t, l], rows[t, l - c], n, gd, ga)
            kd, cd = _best_k(gd, d)
            cl = _gamma_bits(d + 1) + cd
            mode = 0 if n <= cl else 1
            kad, cad = _best_k(ga, d)
            cost = 1 + min(n, cl) + cad
            if cost < best:
                bc, bmode, bk1, bk2, best = c, mode, kd, kad, cost
        plan[t, l, 0], plan[t, l, 1], plan[t, l, 2], plan[t, l, 3] = bc, bmode, bk1, bk2
        bits += _choice_bits(R, l) + best
    nbytes[t] = (bits + 7) // 8


@njit(inline="always", nogil=True, cache=True)
def _write_row(rows, pos, R, ratio, plan, offs, buf, err, t):
    T, L, K = rows.shape
    gd = np.empty(K + 1, np.int64)
    ga = np.empty(K + 1, np.int64)
    p = offs[t]
    acc = np.int64(0)
    na = 0
    N = (pos[t] + 1) // ratio
    n = min(K, N)
    for l in range(L):
        c, mode, k1, k2 = plan[t, l, 0], plan[t, l, 1], plan[t, l, 2], plan[t, l, 3]
        cb = _choice_bits(R, l)
        if cb:
            p, acc, na = _w(buf, p, acc, na, c, cb)
        if c == 0:
            m = _alone_gaps(rows[t, l], n, N, gd)
            if m:
                p, acc, na = _w(buf, p, acc, na, k1, 4)
                for i in range(m):
                    p, acc, na = _rice_w(buf, p, acc, na, gd[i], k1)
        else:
            ref = rows[t, l - c]
            d = _cross_gaps(rows[t, l], ref, n, gd, ga)
            p, acc, na = _w(buf, p, acc, na, mode, 1)
            if mode == 0:
                i = 0
                v = nb = 0
                for j in range(n):  # mask bit 1 = reference slot dropped
                    while i < n and rows[t, l, i] < ref[j]:
                        i += 1
                    if not (i < n and rows[t, l, i] == ref[j]):
                        v |= 1 << nb
                    nb += 1
                    if nb == 32:
                        p, acc, na = _w(buf, p, acc, na, v, 32)
                        v = nb = 0
                if nb:
                    p, acc, na = _w(buf, p, acc, na, v, nb)
            else:
                p, acc, na = _gamma_w(buf, p, acc, na, d + 1)
                if d:
                    p, acc, na = _w(buf, p, acc, na, k1, 4)
                    for i in range(d):
                        p, acc, na = _rice_w(buf, p, acc, na, gd[i], k1)
            if d:
                p, acc, na = _w(buf, p, acc, na, k2, 4)
                for i in range(d):
                    p, acc, na = _rice_w(buf, p, acc, na, ga[i], k2)
    if na:
        buf[p] = acc & 255
        p += 1
    if p != offs[t + 1]:
        err[t] = 1


@njit(nogil=True, cache=True)
def _decode_token(buf, p, out, t, L, K, n, N, R):
    """Decode the first L layers of the token whose bits start at byte p into out[t]."""
    keep = np.empty(K, np.int64)
    add = np.empty(K, np.int64)
    acc = np.int64(0)
    na = 0
    for l in range(L):
        row = out[t, l]
        cb = _choice_bits(R, l)
        c = 1 if (R == 1 and l > 0) else 0
        if cb:
            p, acc, na, c = _rd(buf, p, acc, na, cb)
        if c == 0:
            if n >= N:
                for i in range(n):
                    row[i] = i
            else:
                p, acc, na, k = _rd(buf, p, acc, na, 4)
                prev = -1
                if 2 * n <= N:
                    for i in range(n):
                        p, acc, na, g = _rdrice(buf, p, acc, na, k)
                        prev += g + 1
                        row[i] = prev
                else:  # complement: read the N - n missing ids, emit the rest
                    m = N - n
                    for i in range(m):
                        p, acc, na, g = _rdrice(buf, p, acc, na, k)
                        prev += g + 1
                        add[i] = prev
                    j = o = 0
                    for x in range(N):
                        if j < m and add[j] == x:
                            j += 1
                        else:
                            row[o] = x
                            o += 1
        else:
            ref = out[t, l - c]
            for j in range(n):
                keep[j] = 1
            p, acc, na, mode = _rd(buf, p, acc, na, 1)
            d = 0
            if mode == 0:
                for j0 in range(0, n, 32):
                    nb = min(32, n - j0)
                    p, acc, na, v = _rd(buf, p, acc, na, nb)
                    while v:
                        b = 0
                        while not (v >> b) & 1:
                            b += 1
                        keep[j0 + b] = 0
                        d += 1
                        v &= v - 1
            else:
                p, acc, na, b = _rdu(buf, p, acc, na)  # gamma
                p, acc, na, lo = _rd(buf, p, acc, na, b)
                d = ((1 << b) | lo) - 1
                if d:
                    p, acc, na, k = _rd(buf, p, acc, na, 4)
                    q = -1
                    for i in range(d):
                        p, acc, na, g = _rdrice(buf, p, acc, na, k)
                        q += g + 1
                        keep[q] = 0
            if d:
                p, acc, na, k = _rd(buf, p, acc, na, 4)
                r, j = -1, 0
                for i in range(d):  # rank among non-reference ids -> id
                    p, acc, na, g = _rdrice(buf, p, acc, na, k)
                    r += g + 1
                    x = r + j
                    while j < n and ref[j] <= x:
                        j += 1
                        x = r + j
                    add[i] = x
            i = o = 0
            for j in range(n):  # merge kept reference ids with adds
                if keep[j]:
                    while i < d and add[i] < ref[j]:
                        row[o] = add[i]
                        o += 1
                        i += 1
                    row[o] = ref[j]
                    o += 1
            while i < d:
                row[o] = add[i]
                o += 1
                i += 1
        for i in range(n, K):
            row[i] = -1


@njit(inline="always", nogil=True, cache=True)
def _decode_row(buf, offs, pad, out, pos0, ratio, R, t):
    T, L, K = out.shape
    if pad[t]:
        for l in range(L):
            for i in range(K):
                out[t, l, i] = -1
        return
    N = (pos0 + t + 1) // ratio
    _decode_token(buf, offs[t], out, t, L, K, min(K, N), N, R)


# ---------------------------------------------------------------- drivers
@njit(nogil=True, cache=True)
def sort_check_ser(rows, pos, ratio):
    out = np.empty_like(rows)
    bad = np.zeros(rows.shape[0], np.uint8)
    for t in range(rows.shape[0]):
        _sort_check_row(rows, pos, ratio, out, bad, t)
    return out, bad


@njit(nogil=True, cache=True, parallel=True)
def sort_check_par(rows, pos, ratio):
    out = np.empty_like(rows)
    bad = np.zeros(rows.shape[0], np.uint8)
    for t in prange(rows.shape[0]):
        _sort_check_row(rows, pos, ratio, out, bad, t)
    return out, bad


@njit(nogil=True, cache=True)
def plan_ser(rows, pos, R, ratio):
    T, L, K = rows.shape
    plan = np.zeros((T, L, 4), np.int8)
    nbytes = np.zeros(T, np.int64)
    for t in range(T):
        _plan_row(rows, pos, R, ratio, plan, nbytes, t)
    return plan, nbytes


@njit(nogil=True, cache=True, parallel=True)
def plan_par(rows, pos, R, ratio):
    T, L, K = rows.shape
    plan = np.zeros((T, L, 4), np.int8)
    nbytes = np.zeros(T, np.int64)
    for t in prange(T):
        _plan_row(rows, pos, R, ratio, plan, nbytes, t)
    return plan, nbytes


@njit(nogil=True, cache=True)
def write_ser(rows, pos, R, ratio, plan, offs, buf):
    err = np.zeros(rows.shape[0], np.uint8)
    for t in range(rows.shape[0]):
        _write_row(rows, pos, R, ratio, plan, offs, buf, err, t)
    return err


@njit(nogil=True, cache=True, parallel=True)
def write_par(rows, pos, R, ratio, plan, offs, buf):
    err = np.zeros(rows.shape[0], np.uint8)
    for t in prange(rows.shape[0]):
        _write_row(rows, pos, R, ratio, plan, offs, buf, err, t)
    return err


@njit(nogil=True, cache=True)
def decode_ser(buf, offs, pad, out, pos0, ratio, R):
    for t in range(out.shape[0]):
        _decode_row(buf, offs, pad, out, pos0, ratio, R, t)


@njit(nogil=True, cache=True, parallel=True)
def decode_par(buf, offs, pad, out, pos0, ratio, R):
    for t in prange(out.shape[0]):
        _decode_row(buf, offs, pad, out, pos0, ratio, R, t)
