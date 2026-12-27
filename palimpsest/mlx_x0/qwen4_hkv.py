"""HorizonKV NVMe Direct-I/O L4 Drop-In Engine for Qwen4-35B-A3B (`qwen4_exp`).

Stock Qwen4-35B-A3B uses 30 O(1) linear-attention layers + 10 full-attention layers equipped
with QSAIndexer (selecting top 2,048 tokens / 512 4-token blocks per query). Even with sparse
compute, stock Qwen4 still pins ALL 1,048,576 bf16 K/V vectors (20.0 GiB) + QSAIndexer keys
(5.0 GiB) = **25.0 GiB of GPU VRAM** per 1M-token session (100 GiB at B=4).

HorizonKV replaces ONLY the 10 full-attention caches with:
  1. O(1) GPU working state (`~10 MiB` hot window + `~40–44 MiB` cached decode working set =
     `~50–54 MiB` total active full-attention KV across all 10 layers).
  2. O(T) NVMe Direct-I/O (`F_NOCACHE` on macOS, page-aligned `fdatasync` + `POSIX_FADV_DONTNEED`
     on Linux) L4 cold store aligned to QSAIndexer's 4-token block granularity (`4,128 B` int8 K/V
     block + `256 B` fp16 indexer block + `260 B` Level-2 B=64 Super-Box):
       - **0.000 MiB permanent GPU VRAM** for cold K/V and cold indexer keys.
       - **O(1) permanent Host RAM** (`< 16 KiB/layer`, `0 B` on 256-tok boundary) for writable
         NVMe caches; O(T) NVMe disk storage (`~1.07 GiB/layer` at 1M tokens).
       - Exact full-scan per-query QSAIndexer selection for all `S > 1` chunks (zero cross-token
         cap) and for `S == 1` up to ~102K tokens (`n_sboxes <= 400`), with `int8` KV blocks.
       - Approximate fixed-budget (`top_sboxes=256`) Level-2 B=64 Super-Box pruning (using sound
         float32 upper bounds + Higham rounding margin + midpoint scores) for `S == 1` live decode
         refreshes above ~102K tokens (`refresh_interval`).
"""

from __future__ import annotations

import concurrent.futures
import copy
import fcntl
import json
import math
import os
import resource
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_IS_DARWIN = sys.platform == "darwin"
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_PAGE_SIZE = max(4096, int(os.sysconf("SC_PAGE_SIZE"))) if hasattr(os, "sysconf") else 4096
_NOFILE_BUMPED = False
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_FP16_MIN_POS = float(np.nextafter(np.float16(0.0), np.float16(np.inf)))
_LINUX_SYNC_INTERVAL_BYTES = 16 * 1024 * 1024


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite on fd={fd}: wrote {written}/{total} bytes at offset {offset}")
        written += n


def _pread_all(fd: int, length: int, offset: int) -> bytes:
    if length <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            raise EOFError(f"Short pread on fd={fd}: read {length - remaining}/{length} bytes at offset {offset}")
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        pos += n
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _fsync_dir(directory: Path) -> None:
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass


def _copy_fd_prefix(src_fd: int, dst_fd: int, n_bytes: int, chunk_sz: int = 16 * 1024 * 1024) -> None:
    """Stream-copy exact prefix of n_bytes from src_fd to dst_fd in bounded 16 MiB chunks without warming OS cache."""
    pos = 0
    while pos < n_bytes:
        want = min(chunk_sz, n_bytes - pos)
        buf = _pread_all(src_fd, want, pos)
        _pwrite_all(dst_fd, buf, pos)
        _drop_page_cache(src_fd, pos, want)
        _drop_page_cache(dst_fd, pos, want, sync=True)
        pos += want


def _copy_exact_prefix(
    src_fd: int,
    dst_path: Path,
    n_bytes: int,
    overlay: Optional[bytes | memoryview] = None,
) -> None:
    """Copy exact prefix of n_bytes from src_fd (+ optional overlay) into dst_path atomically with F_NOCACHE + fsync."""
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp_{uuid.uuid4().hex[:8]}")
    dfd = os.open(str(tmp_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        _enable_nocache(dfd)
        if n_bytes > 0:
            _copy_fd_prefix(src_fd, dfd, n_bytes)
        ov_len = len(overlay) if overlay is not None else 0
        if overlay is not None and ov_len > 0:
            _pwrite_all(dfd, overlay, n_bytes)
            _drop_page_cache(dfd, n_bytes, ov_len, sync=True)
        os.fsync(dfd)
        _drop_page_cache(dfd, 0, n_bytes + ov_len)
    except Exception:
        os.close(dfd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(dfd)
    os.replace(str(tmp_path), str(dst_path))


def _mx_to_lossless_np(arr: mx.array) -> tuple[np.ndarray, str]:
    """Losslessly serialize an MLX array (bfloat16 stored as raw uint16 bits!)."""
    dt = str(arr.dtype)
    if arr.dtype == mx.bfloat16:
        raw = arr.view(mx.uint16)
        mx.eval(raw)
        return np.array(raw, copy=True), "bfloat16"
    mx.eval(arr)
    return np.array(arr, copy=True), dt


def _np_to_lossless_mx(arr_np: np.ndarray, dtype_str: str) -> mx.array:
    """Restore an MLX array losslessly from `_mx_to_lossless_np`."""
    if "bfloat16" in dtype_str and arr_np.dtype == np.uint16:
        return mx.array(arr_np).view(mx.bfloat16)
    out = mx.array(arr_np)
    if "bfloat16" in dtype_str:
        return out.astype(mx.bfloat16)
    if "float16" in dtype_str:
        return out.astype(mx.float16)
    if "float32" in dtype_str:
        return out.astype(mx.float32)
    return out


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        _NVME_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    return _NVME_POOL


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    if _IS_DARWIN:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


def _drop_page_cache(fd: int, offset: int = 0, length: int = 0, *, sync: bool = False) -> None:
    """Evict Linux OS page cache on 4 KiB-aligned boundaries (flushing dirty pages when sync=True)."""
    if (not _IS_DARWIN) and _HAS_FADVISE and fd >= 0:
        try:
            if sync:
                if hasattr(os, "fdatasync"):
                    os.fdatasync(fd)
                else:
                    os.fsync(fd)
            if offset == 0 and length == 0:
                aligned_off, aligned_len = 0, 0
            else:
                pg = _PAGE_SIZE
                aligned_off = (max(0, int(offset)) // pg) * pg
                if length > 0:
                    end = max(0, int(offset)) + int(length)
                    aligned_end = ((end + pg - 1) // pg) * pg
                    aligned_len = aligned_end - aligned_off
                else:
                    aligned_len = 0
            os.posix_fadvise(fd, aligned_off, aligned_len, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale s >= amax / 127.0 so 127 * float32(s) >= amax (exact zero-underestimation)."""
    amax_f64 = np.asarray(amax, dtype=np.float64)
    raw = np.maximum(amax_f64 / 127.0, _FP16_MIN_POS).astype(np.float16)
    # Handle any float16 underflow or downward rounding strictly
    for _ in range(4):
        under = (raw.astype(np.float64) * 127.0) < amax_f64
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


class HorizonQwen4LayerCache:
    """Drop-in O(1)-GPU + O(1)-Host-RAM / O(T)-NVMe Direct-I/O cache for one Qwen4 full_attention layer."""

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        idx_dim: int = 128,
        compress_ratio: int = 4,
        disk_path: Optional[Path] = None,
        hot_window: int = 512,
        refresh_interval: int = 16,
        dtype: mx.Dtype = mx.bfloat16,
        unlink_on_close: bool = True,
    ):
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.idx_dim = int(idx_dim)
        self.r = int(compress_ratio)
        self.hot_window = max(1, int(hot_window))
        self.refresh_interval = max(1, int(refresh_interval))
        self.dtype = dtype
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)

        self.offset: int = 0
        self.n_blocks: int = 0
        self.sbox_size: int = 64  # 64 QSAIndexer blocks (256 tokens) per Level-2 Super-Box
        self.n_sboxes: int = 0
        self._sbox_tail_n: int = 0

        # Immutable prefix + isolated in-memory overlay (used by snapshot() & load_qwen4_session())
        self._readonly_base: bool = False
        self._base_n_blocks: int = 0
        self._base_n_sboxes: int = 0
        self._ov_kv: Optional[np.ndarray] = None
        self._ov_idx: Optional[np.ndarray] = None
        self._ov_sbox: Optional[np.ndarray] = None
        self._ov_cap: int = 0
        self._ov_sbox_cap: int = 0
        self._linux_dirty_bytes: int = 0

        # O(1) GPU working state
        self.idx_tail: Optional[mx.array] = None      # (1, <r, idx_dim)
        self.kv_tail_k: Optional[mx.array] = None     # (1, G, <r, D)
        self.kv_tail_v: Optional[mx.array] = None     # (1, G, <r, D)
        self.hot_k: Optional[mx.array] = None         # (1, G, <=W, D)
        self.hot_v: Optional[mx.array] = None         # (1, G, <=W, D)
        self.hot_start: int = 0

        # Cached decode L4 working set (reused across refresh_interval steps for flat fast decode!)
        self._dec_k: Optional[mx.array] = None        # (1, G, <=2048, D)
        self._dec_v: Optional[mx.array] = None        # (1, G, <=2048, D)
        self._dec_max_pos: int = -1                   # all tokens <= _dec_max_pos covered by _dec_k/v
        self._dec_age: int = 0
        self._refresh_count: int = 0                  # telemetry counter for live L4 refreshes!

        # Packed block dtypes (aligned to QSAIndexer's 4-token block!)
        G, r, D, Di = self.n_kv_heads, self.r, self.head_dim, self.idx_dim
        self._kv_dtype = np.dtype(
            [
                ("k", np.int8, (G, r, D)),
                ("v", np.int8, (G, r, D)),
                ("ks", np.float16, (G, r)),
                ("vs", np.float16, (G, r)),
            ],
            align=False,
        )
        self._idx_dtype = np.dtype(
            [
                ("bk", np.float16, (Di,)),
            ],
            align=False,
        )
        # Level-2 exact [floor(min), ceil(max)] Super-Box over 64 QSAIndexer blocks (260 B -> 1.01 MiB @ 1M!)
        self._sbox_dtype = np.dtype(
            [
                ("bmin", np.int8, (Di,)),
                ("bmax", np.int8, (Di,)),
                ("bscale", np.float16),
                ("pad", np.uint16),
            ],
            align=False,
        )
        self._kv_bytes = int(self._kv_dtype.itemsize)
        self._idx_bytes = int(self._idx_dtype.itemsize)
        self._sbox_bytes = int(self._sbox_dtype.itemsize)
        self._sbox_tail = np.empty((self.sbox_size, Di), dtype=np.float16)

        # RAM fallback lists (used only if disk_path is None)
        self._ram_kv: Optional[np.ndarray] = None
        self._ram_idx: Optional[np.ndarray] = None
        self._ram_sbox: Optional[np.ndarray] = None
        self._ram_cap: int = 0
        self._ram_sbox_cap: int = 0

        # NVMe Direct-I/O file descriptors
        self._kv_fd: int = -1
        self._idx_fd: int = -1
        self._sbox_fd: int = -1
        self._kv_file: Optional[Path] = None
        self._idx_file: Optional[Path] = None
        self._sbox_file: Optional[Path] = None
        self._owns_fds: bool = True

        if self.disk_path is not None:
            _ensure_nofile(4096)
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            self._kv_file = Path(f"{self.disk_path}.kv")
            self._idx_file = Path(f"{self.disk_path}.idx")
            self._sbox_file = Path(f"{self.disk_path}.sbox")
            self._kv_fd = os.open(str(self._kv_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            self._idx_fd = os.open(str(self._idx_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            self._sbox_fd = os.open(str(self._sbox_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            _enable_nocache(self._kv_fd)
            _enable_nocache(self._idx_fd)
            _enable_nocache(self._sbox_fd)

    # Compatibility with Qwen4ExpModel.__call__ and mlx_lm LRUPromptCache / _BaseCache
    def __getitem__(self, idx: int) -> "HorizonQwen4LayerCache":
        return self

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None):
        if N == 1:
            return None
        return "causal"

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes() + self.host_bytes()

    def is_trimmable(self) -> bool:
        return False

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    def close(self) -> None:
        if not getattr(self, "_owns_fds", False):
            return
        for attr in ("_kv_fd", "_idx_fd", "_sbox_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
                setattr(self, attr, -1)
        if getattr(self, "_unlink_on_close", False):
            for p in (
                getattr(self, "_kv_file", None),
                getattr(self, "_idx_file", None),
                getattr(self, "_sbox_file", None),
            ):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass

    def __del__(self) -> None:
        self.close()

    def snapshot(self) -> "HorizonQwen4LayerCache":
        """Isolated lightweight fork with duped FDs and private append overlay (parent-close & sibling-write safe)."""
        kv_dup = -1
        idx_dup = -1
        sbox_dup = -1
        if self.is_disk:
            if self._kv_fd < 0 or self._idx_fd < 0:
                raise ValueError("Cannot snapshot a closed disk-backed HorizonQwen4LayerCache")
            try:
                kv_dup = os.dup(self._kv_fd)
                idx_dup = os.dup(self._idx_fd)
                if self._sbox_fd >= 0:
                    sbox_dup = os.dup(self._sbox_fd)
            except Exception:
                for fd in (kv_dup, idx_dup, sbox_dup):
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except Exception:
                            pass
                raise

        ns = copy.copy(self)
        if self.is_disk:
            ns._kv_fd = kv_dup
            ns._idx_fd = idx_dup
            ns._sbox_fd = sbox_dup
            ns._owns_fds = True
            ns._unlink_on_close = False
        else:
            ns._owns_fds = False
            ns._unlink_on_close = False

        if self._readonly_base:
            ns._readonly_base = True
            ns._base_n_blocks = self._base_n_blocks
            ns._base_n_sboxes = self._base_n_sboxes
            ov_n = self.n_blocks - self._base_n_blocks
            if ov_n > 0 and self._ov_kv is not None and self._ov_idx is not None:
                ns._ov_kv = self._ov_kv[:ov_n].copy()
                ns._ov_idx = self._ov_idx[:ov_n].copy()
                ns._ov_cap = ov_n
            else:
                ns._ov_kv = None
                ns._ov_idx = None
                ns._ov_cap = 0
            ov_sb = self.n_sboxes - self._base_n_sboxes
            if ov_sb > 0 and self._ov_sbox is not None:
                ns._ov_sbox = self._ov_sbox[:ov_sb].copy()
                ns._ov_sbox_cap = ov_sb
            else:
                ns._ov_sbox = None
                ns._ov_sbox_cap = 0
        else:
            ns._readonly_base = True
            ns._base_n_blocks = self.n_blocks
            ns._base_n_sboxes = self.n_sboxes
            ns._ov_kv = None
            ns._ov_idx = None
            ns._ov_sbox = None
            ns._ov_cap = 0
            ns._ov_sbox_cap = 0

        ns._sbox_tail = self._sbox_tail.copy()
        ns._dec_k = None
        ns._dec_v = None
        ns._dec_max_pos = -1
        ns._dec_age = 0
        ns._linux_dirty_bytes = 0
        return ns

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonQwen4LayerCache":
        """Independent writable fork compatible with mlx_lm LRUPromptCache prefix reuse (16 MiB streaming copy)."""
        if self.is_disk and self.disk_path is not None:
            fork_dp = self.disk_path.with_name(f"{self.disk_path.name}.fork_{uuid.uuid4().hex[:8]}")
        else:
            fork_dp = None
        nc = HorizonQwen4LayerCache(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            idx_dim=self.idx_dim,
            compress_ratio=self.r,
            disk_path=fork_dp,
            hot_window=self.hot_window,
            refresh_interval=self.refresh_interval,
            dtype=self.dtype,
            unlink_on_close=True,
        )
        try:
            memo[id(self)] = nc
            nc.offset = self.offset
            nc.n_blocks = self.n_blocks
            nc.n_sboxes = self.n_sboxes
            nc._sbox_tail_n = self._sbox_tail_n
            nc._sbox_tail = self._sbox_tail.copy()
            nc.hot_start = self.hot_start
            nc._dec_max_pos = self._dec_max_pos
            nc._dec_age = self._dec_age
            nc._refresh_count = self._refresh_count
            for attr in ("idx_tail", "kv_tail_k", "kv_tail_v", "hot_k", "hot_v", "_dec_k", "_dec_v"):
                arr = getattr(self, attr)
                setattr(nc, attr, mx.contiguous(arr) if arr is not None else None)
            base_n = self._base_n_blocks if self._readonly_base else self.n_blocks
            ov_n = self.n_blocks - base_n
            base_sb = self._base_n_sboxes if self._readonly_base else self.n_sboxes
            ov_sb = self.n_sboxes - base_sb
            if self.is_disk and nc.is_disk:
                if base_n > 0:
                    _copy_fd_prefix(self._kv_fd, nc._kv_fd, base_n * self._kv_bytes)
                    _copy_fd_prefix(self._idx_fd, nc._idx_fd, base_n * self._idx_bytes)
                if ov_n > 0 and self._ov_kv is not None and self._ov_idx is not None:
                    kv_b = self._ov_kv[:ov_n].tobytes()
                    idx_b = self._ov_idx[:ov_n].tobytes()
                    _pwrite_all(nc._kv_fd, kv_b, base_n * self._kv_bytes)
                    _pwrite_all(nc._idx_fd, idx_b, base_n * self._idx_bytes)
                    _drop_page_cache(nc._kv_fd, base_n * self._kv_bytes, len(kv_b), sync=True)
                    _drop_page_cache(nc._idx_fd, base_n * self._idx_bytes, len(idx_b), sync=True)
                if base_sb > 0 and self._sbox_fd >= 0:
                    _copy_fd_prefix(self._sbox_fd, nc._sbox_fd, base_sb * self._sbox_bytes)
                if ov_sb > 0 and self._ov_sbox is not None:
                    sb_b = self._ov_sbox[:ov_sb].tobytes()
                    _pwrite_all(nc._sbox_fd, sb_b, base_sb * self._sbox_bytes)
                    _drop_page_cache(nc._sbox_fd, base_sb * self._sbox_bytes, len(sb_b), sync=True)
            elif not self.is_disk and self.n_blocks > 0:
                nc._ensure_ram_cap(self.n_blocks)
                if base_n > 0:
                    nc._ram_kv[:base_n] = self._ram_kv[:base_n]
                    nc._ram_idx[:base_n] = self._ram_idx[:base_n]
                if ov_n > 0 and self._ov_kv is not None and self._ov_idx is not None:
                    nc._ram_kv[base_n : self.n_blocks] = self._ov_kv[:ov_n]
                    nc._ram_idx[base_n : self.n_blocks] = self._ov_idx[:ov_n]
                if self.n_sboxes > 0:
                    nc._ram_sbox = np.empty((self.n_sboxes,), dtype=self._sbox_dtype)
                    nc._ram_sbox_cap = self.n_sboxes
                    if base_sb > 0 and self._ram_sbox is not None:
                        nc._ram_sbox[:base_sb] = self._ram_sbox[:base_sb]
                    if ov_sb > 0 and self._ov_sbox is not None:
                        nc._ram_sbox[base_sb : self.n_sboxes] = self._ov_sbox[:ov_sb]
        except Exception:
            nc.close()
            raise
        return nc

    def hot_kv_bytes(self) -> int:
        """GPU VRAM bytes held by the hot window and partial tails."""
        tot = 0
        for arr in (self.hot_k, self.hot_v, self.kv_tail_k, self.kv_tail_v, self.idx_tail):
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def working_set_bytes(self) -> int:
        """GPU VRAM bytes held by the cached decode working set (_dec_k, _dec_v)."""
        tot = 0
        for arr in (self._dec_k, self._dec_v):
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def gpu_kv_bytes(self) -> int:
        """Exact total active GPU VRAM bytes held by this layer's KV cache (hot window + live decode working set)."""
        return self.hot_kv_bytes() + self.working_set_bytes()

    def host_bytes(self) -> int:
        """Exact host RAM bytes held by L4 (< 16 KiB tail in writable NVMe mode; includes overlay if forked/loaded)."""
        if self.is_disk:
            ov_bytes = 0
            if self._readonly_base:
                ov_n = max(0, self.n_blocks - self._base_n_blocks)
                ov_sb = max(0, self.n_sboxes - self._base_n_sboxes)
                ov_bytes = ov_n * (self._kv_bytes + self._idx_bytes) + ov_sb * self._sbox_bytes
            return int(self._sbox_tail_n * self._idx_bytes + ov_bytes)
        return int(self.n_blocks * (self._kv_bytes + self._idx_bytes) + self.n_sboxes * self._sbox_bytes)

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        if self._readonly_base:
            return int(
                self._base_n_blocks * (self._kv_bytes + self._idx_bytes)
                + self._base_n_sboxes * self._sbox_bytes
            )
        return int(self.n_blocks * (self._kv_bytes + self._idx_bytes) + self.n_sboxes * self._sbox_bytes)

    def _ensure_ram_cap(self, need: int) -> None:
        if need <= self._ram_cap:
            return
        nc = max(256, self._ram_cap * 2)
        while nc < need:
            nc *= 2
        nkv = np.empty((nc,), dtype=self._kv_dtype)
        nidx = np.empty((nc,), dtype=self._idx_dtype)
        if self.n_blocks > 0:
            nkv[: self.n_blocks] = self._ram_kv[: self.n_blocks]
            nidx[: self.n_blocks] = self._ram_idx[: self.n_blocks]
        self._ram_kv = nkv
        self._ram_idx = nidx
        self._ram_cap = nc

    def _ensure_ov_cap(self, need: int) -> None:
        if need <= self._ov_cap and self._ov_kv is not None and self._ov_idx is not None:
            return
        nc = max(64, self._ov_cap * 2)
        while nc < need:
            nc *= 2
        nkv = np.empty((nc,), dtype=self._kv_dtype)
        nidx = np.empty((nc,), dtype=self._idx_dtype)
        cur = max(0, self.n_blocks - self._base_n_blocks)
        if cur > 0 and self._ov_kv is not None and self._ov_idx is not None:
            nkv[:cur] = self._ov_kv[:cur]
            nidx[:cur] = self._ov_idx[:cur]
        self._ov_kv = nkv
        self._ov_idx = nidx
        self._ov_cap = nc

    def _ensure_ov_sbox_cap(self, need: int) -> None:
        if need <= self._ov_sbox_cap and self._ov_sbox is not None:
            return
        nc = max(16, self._ov_sbox_cap * 2)
        while nc < need:
            nc *= 2
        nsb = np.empty((nc,), dtype=self._sbox_dtype)
        cur = max(0, self.n_sboxes - self._base_n_sboxes)
        if cur > 0 and self._ov_sbox is not None:
            nsb[:cur] = self._ov_sbox[:cur]
        self._ov_sbox = nsb
        self._ov_sbox_cap = nc

    def _maybe_flush_linux_writes(self, added_bytes: int) -> None:
        if _IS_DARWIN or not _HAS_FADVISE:
            return
        self._linux_dirty_bytes += added_bytes
        if self._linux_dirty_bytes >= _LINUX_SYNC_INTERVAL_BYTES:
            for fd in (self._kv_fd, self._idx_fd, self._sbox_fd):
                if fd >= 0:
                    _drop_page_cache(fd, 0, 0, sync=True)
            self._linux_dirty_bytes = 0

    def append_blocks(
        self,
        k_blk: mx.array,   # (1, G, nb*r, D)
        v_blk: mx.array,   # (1, G, nb*r, D)
        idx_blk: mx.array, # (1, nb, Di) post-layernorm & post-block-RoPE compressed keys
    ) -> None:
        nb = int(idx_blk.shape[1])
        if nb == 0:
            return
        G, r, D, Di = self.n_kv_heads, self.r, self.head_dim, self.idx_dim

        # Per-token symmetric int8 quantization of K and V on GPU (clamped fp16 scale -> zero div-by-0 / inf NaNs!)
        kf = k_blk[0].reshape(G, nb, r, D).transpose(1, 0, 2, 3).astype(mx.float32)  # (nb, G, r, D)
        vf = v_blk[0].reshape(G, nb, r, D).transpose(1, 0, 2, 3).astype(mx.float32)
        ks = mx.clip(mx.max(mx.abs(kf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0).astype(mx.float16)
        ki = mx.clip(mx.round(kf / ks.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        vs = mx.clip(mx.max(mx.abs(vf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0).astype(mx.float16)
        vi = mx.clip(mx.round(vf / vs.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)

        # Exact fp16 storage of compressed QSAIndexer keys (zero rank drift across 262,144 blocks at 1M!)
        bf = idx_blk[0].astype(mx.float16)  # (nb, Di)
        mx.eval(ki, ks, vi, vs, bf)

        kv_rec = np.empty((nb,), dtype=self._kv_dtype)
        kv_rec["k"] = np.array(ki)
        kv_rec["v"] = np.array(vi)
        kv_rec["ks"] = np.array(ks)[..., 0]
        kv_rec["vs"] = np.array(vs)[..., 0]

        idx_np = np.array(bf)
        idx_rec = np.empty((nb,), dtype=self._idx_dtype)
        idx_rec["bk"] = idx_np

        if self._readonly_base:
            ov_n = self.n_blocks - self._base_n_blocks
            self._ensure_ov_cap(ov_n + nb)
            self._ov_kv[ov_n : ov_n + nb] = kv_rec
            self._ov_idx[ov_n : ov_n + nb] = idx_rec
        elif self.is_disk:
            kv_off = self.n_blocks * self._kv_bytes
            idx_off = self.n_blocks * self._idx_bytes
            kv_b = kv_rec.tobytes()
            idx_b = idx_rec.tobytes()
            _pwrite_all(self._kv_fd, kv_b, kv_off)
            _pwrite_all(self._idx_fd, idx_b, idx_off)
            self._maybe_flush_linux_writes(len(kv_b) + len(idx_b))
        else:
            self._ensure_ram_cap(self.n_blocks + nb)
            self._ram_kv[self.n_blocks : self.n_blocks + nb] = kv_rec
            self._ram_idx[self.n_blocks : self.n_blocks + nb] = idx_rec
        self.n_blocks += nb

        # Update Level-2 B=64 outward-rounded [floor(min), ceil(max)] Super-Box index
        self._append_sbox_keys(idx_np)

    def _append_sbox_keys(self, idx_np: np.ndarray) -> None:
        """Flush complete sbox_size=64 groups of QSAIndexer keys into outward-rounded Super-Boxes."""
        SB = self.sbox_size
        if self._sbox_tail_n > 0:
            comb = np.concatenate([self._sbox_tail[: self._sbox_tail_n], idx_np], axis=0)
        else:
            comb = idx_np
        tot = int(comb.shape[0])
        n_new = tot // SB
        rem = tot % SB
        if n_new > 0:
            n_fl = n_new * SB
            grp = comb[:n_fl].reshape(n_new, SB, self.idx_dim).astype(np.float64)
            xmin = grp.min(axis=1)
            xmax = grp.max(axis=1)
            amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)
            bscale = _fp16_scale_ceil(amax)
            s_f64 = bscale.astype(np.float64)[:, None]
            s_f32 = bscale.astype(np.float32)[:, None]
            bmin = np.clip(np.floor(xmin / s_f64), -127.0, 127.0).astype(np.int8)
            bmax = np.clip(np.ceil(xmax / s_f64), -127.0, 127.0).astype(np.int8)
            # IEEE-754 outward-rounding verification guard in float32
            bad_lo = (bmin.astype(np.float32) * s_f32) > xmin.astype(np.float32)
            if np.any(bad_lo):
                bmin = np.where(bad_lo, np.maximum(bmin.astype(np.int16) - 1, -127), bmin).astype(np.int8)
            bad_hi = (bmax.astype(np.float32) * s_f32) < xmax.astype(np.float32)
            if np.any(bad_hi):
                bmax = np.where(bad_hi, np.minimum(bmax.astype(np.int16) + 1, 127), bmax).astype(np.int8)

            srecs = np.empty((n_new,), dtype=self._sbox_dtype)
            srecs["bmin"] = bmin
            srecs["bmax"] = bmax
            srecs["bscale"] = bscale
            srecs["pad"] = 0
            if self._readonly_base:
                ov_sb = self.n_sboxes - self._base_n_sboxes
                self._ensure_ov_sbox_cap(ov_sb + n_new)
                self._ov_sbox[ov_sb : ov_sb + n_new] = srecs
            elif self.is_disk:
                off = self.n_sboxes * self._sbox_bytes
                sb_b = srecs.tobytes()
                _pwrite_all(self._sbox_fd, sb_b, off)
                self._maybe_flush_linux_writes(len(sb_b))
            else:
                if self.n_sboxes + n_new > self._ram_sbox_cap:
                    nc = max(64, self._ram_sbox_cap * 2)
                    while nc < self.n_sboxes + n_new:
                        nc *= 2
                    nsb = np.empty((nc,), dtype=self._sbox_dtype)
                    if self.n_sboxes > 0:
                        nsb[: self.n_sboxes] = self._ram_sbox[: self.n_sboxes]
                    self._ram_sbox = nsb
                    self._ram_sbox_cap = nc
                self._ram_sbox[self.n_sboxes : self.n_sboxes + n_new] = srecs
            self.n_sboxes += n_new
            if rem > 0:
                self._sbox_tail[:rem] = comb[n_fl:]
        elif rem > 0:
            self._sbox_tail[:rem] = comb
        self._sbox_tail_n = rem

    def read_sbox_range(self, sb0: int, sb1: int) -> np.ndarray:
        cnt = sb1 - sb0
        if cnt <= 0:
            return np.empty((0,), dtype=self._sbox_dtype)
        if self._readonly_base:
            base_sb = self._base_n_sboxes
            parts: list[np.ndarray] = []
            b_hi = min(sb1, base_sb)
            if sb0 < b_hi:
                if not self.is_disk:
                    parts.append(self._ram_sbox[sb0:b_hi])
                else:
                    off = sb0 * self._sbox_bytes
                    b_cnt = b_hi - sb0
                    raw = _pread_all(self._sbox_fd, b_cnt * self._sbox_bytes, off)
                    _drop_page_cache(self._sbox_fd, off, b_cnt * self._sbox_bytes)
                    parts.append(np.frombuffer(raw, dtype=self._sbox_dtype, count=b_cnt))
            if sb1 > base_sb:
                ov_lo = max(sb0, base_sb) - base_sb
                ov_hi = sb1 - base_sb
                parts.append(self._ov_sbox[ov_lo:ov_hi])
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if not self.is_disk:
            return self._ram_sbox[sb0:sb1]
        off = sb0 * self._sbox_bytes
        raw = _pread_all(self._sbox_fd, cnt * self._sbox_bytes, off)
        _drop_page_cache(self._sbox_fd, off, cnt * self._sbox_bytes)
        return np.frombuffer(raw, dtype=self._sbox_dtype, count=cnt)

    def _read_idx_blocks_base(self, blk_ids: np.ndarray) -> np.ndarray:
        """Read sorted unique block IDs strictly within the base store (RAM or coalesced/QD=16 disk)."""
        tot_blks = int(blk_ids.shape[0])
        if tot_blks == 0:
            return np.empty((0,), dtype=self._idx_dtype)
        if not self.is_disk:
            return self._ram_idx[blk_ids]

        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, tot_blks):
            if int(blk_ids[i]) != int(blk_ids[i - 1]) + 1:
                runs.append((s0, i, int(blk_ids[s0]), int(blk_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, tot_blks, int(blk_ids[s0]), int(blk_ids[tot_blks - 1]) + 1))

        isz = self._idx_bytes
        fd = self._idx_fd
        recs = np.empty((tot_blks,), dtype=self._idx_dtype)
        if len(runs) <= 4:
            for os0, os1, bl, bh in runs:
                cnt = bh - bl
                raw = _pread_all(fd, cnt * isz, bl * isz)
                _drop_page_cache(fd, bl * isz, cnt * isz)
                recs[os0:os1] = np.frombuffer(raw, dtype=self._idx_dtype, count=cnt)
            return recs

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _w(sub: list[tuple[int, int, int, int]]) -> None:
            for os0, os1, bl, bh in sub:
                cnt = bh - bl
                chunk = _pread_all(fd, cnt * isz, bl * isz)
                _drop_page_cache(fd, bl * isz, cnt * isz)
                recs[os0:os1] = np.frombuffer(chunk, dtype=self._idx_dtype, count=cnt)

        futs = [pool.submit(_w, runs[w : w + step]) for w in range(0, len(runs), step)]
        for f in futs:
            f.result()
        return recs

    def read_idx_sboxes(self, sbox_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Coalesced QD=16 read of idx.blk blocks belonging to sorted unique super-box IDs (base + overlay aware)."""
        ns = int(sbox_ids.shape[0])
        SB = self.sbox_size
        if ns == 0:
            return np.empty((0,), dtype=self._idx_dtype), np.empty((0,), dtype=np.int32)
        blk_ids = (sbox_ids[:, None] * SB + np.arange(SB, dtype=np.int32)[None, :]).reshape(-1)
        if self._readonly_base:
            base_n = self._base_n_blocks
            base_mask = blk_ids < base_n
            if bool(np.all(base_mask)):
                return self._read_idx_blocks_base(blk_ids), blk_ids
            if not bool(np.any(base_mask)):
                return self._ov_idx[blk_ids - base_n], blk_ids
            recs = np.empty((blk_ids.shape[0],), dtype=self._idx_dtype)
            recs[base_mask] = self._read_idx_blocks_base(blk_ids[base_mask])
            recs[~base_mask] = self._ov_idx[blk_ids[~base_mask] - base_n]
            return recs, blk_ids
        return self._read_idx_blocks_base(blk_ids), blk_ids

    def read_idx_range(self, b0: int, b1: int) -> np.ndarray:
        cnt = b1 - b0
        if cnt <= 0:
            return np.empty((0,), dtype=self._idx_dtype)
        if self._readonly_base:
            base_n = self._base_n_blocks
            parts: list[np.ndarray] = []
            b_hi = min(b1, base_n)
            if b0 < b_hi:
                if not self.is_disk:
                    parts.append(self._ram_idx[b0:b_hi])
                else:
                    off = b0 * self._idx_bytes
                    b_cnt = b_hi - b0
                    raw = _pread_all(self._idx_fd, b_cnt * self._idx_bytes, off)
                    _drop_page_cache(self._idx_fd, off, b_cnt * self._idx_bytes)
                    parts.append(np.frombuffer(raw, dtype=self._idx_dtype, count=b_cnt))
            if b1 > base_n:
                ov_lo = max(b0, base_n) - base_n
                ov_hi = b1 - base_n
                parts.append(self._ov_idx[ov_lo:ov_hi])
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if not self.is_disk:
            return self._ram_idx[b0:b1]
        off = b0 * self._idx_bytes
        raw = _pread_all(self._idx_fd, cnt * self._idx_bytes, off)
        _drop_page_cache(self._idx_fd, off, cnt * self._idx_bytes)
        return np.frombuffer(raw, dtype=self._idx_dtype, count=cnt)

    def _read_kv_blocks_base(
        self,
        blk_ids: np.ndarray,
        max_gap: int = 8,
        max_run_span: int = 256,
    ) -> np.ndarray:
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        if not self.is_disk:
            return self._ram_kv[blk_ids]
        bsz = self._kv_bytes
        fd = self._kv_fd

        # Build runs with both gap <= max_gap AND total span <= max_run_span (~1 MiB/pread cap!)
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        b_start = int(blk_ids[0])
        b_prev = b_start
        for i in range(1, nb):
            bi = int(blk_ids[i])
            if (bi - b_prev > max_gap) or (bi - b_start + 1 > max_run_span):
                runs.append((s0, i, b_start, b_prev + 1))
                s0 = i
                b_start = bi
            b_prev = bi
        runs.append((s0, nb, b_start, b_prev + 1))

        recs = np.empty((nb,), dtype=self._kv_dtype)
        if len(runs) <= 4:
            for os0, os1, b_lo, b_hi in runs:
                span = b_hi - b_lo
                raw = _pread_all(fd, span * bsz, b_lo * bsz)
                _drop_page_cache(fd, b_lo * bsz, span * bsz)
                arr = np.frombuffer(raw, dtype=self._kv_dtype, count=span)
                if span == (os1 - os0):
                    recs[os0:os1] = arr
                else:
                    recs[os0:os1] = arr[blk_ids[os0:os1] - b_lo]
            return recs

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int]]) -> None:
            for os0, os1, bl, bh in sub_runs:
                span = bh - bl
                c_raw = _pread_all(fd, span * bsz, bl * bsz)
                _drop_page_cache(fd, bl * bsz, span * bsz)
                arr = np.frombuffer(c_raw, dtype=self._kv_dtype, count=span)
                if span == (os1 - os0):
                    recs[os0:os1] = arr
                else:
                    recs[os0:os1] = arr[blk_ids[os0:os1] - bl]

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        for f in futs:
            f.result()
        return recs

    def read_kv_blocks_raw(
        self,
        blk_ids: np.ndarray,
        max_gap: int = 8,
        max_run_span: int = 256,
    ) -> np.ndarray:
        """Bounded-memory QD=16 gap-bridged NVMe Direct-I/O pread into a single preallocated buffer (base + overlay aware)."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        if self._readonly_base:
            base_n = self._base_n_blocks
            base_mask = blk_ids < base_n
            if bool(np.all(base_mask)):
                return self._read_kv_blocks_base(blk_ids, max_gap=max_gap, max_run_span=max_run_span)
            if not bool(np.any(base_mask)):
                return self._ov_kv[blk_ids - base_n]
            recs = np.empty((nb,), dtype=self._kv_dtype)
            recs[base_mask] = self._read_kv_blocks_base(blk_ids[base_mask], max_gap=max_gap, max_run_span=max_run_span)
            recs[~base_mask] = self._ov_kv[blk_ids[~base_mask] - base_n]
            return recs
        return self._read_kv_blocks_base(blk_ids, max_gap=max_gap, max_run_span=max_run_span)

    def dequant_kv_recs(self, recs: np.ndarray) -> tuple[mx.array, mx.array]:
        """Dequantize packed int8 KV records on Metal GPU: (nb, G, r, D) -> (1, G, nb*r, D)."""
        nb = int(recs.shape[0])
        if nb == 0:
            z = mx.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return z, z
        k_i8 = mx.array(recs["k"])
        v_i8 = mx.array(recs["v"])
        ks = mx.array(recs["ks"])[..., None]
        vs = mx.array(recs["vs"])[..., None]
        k = (k_i8.astype(self.dtype) * ks.astype(self.dtype)).transpose(1, 0, 2, 3).reshape(1, self.n_kv_heads, nb * self.r, self.head_dim)
        v = (v_i8.astype(self.dtype) * vs.astype(self.dtype)).transpose(1, 0, 2, 3).reshape(1, self.n_kv_heads, nb * self.r, self.head_dim)
        return k, v

    def read_kv_blocks(self, blk_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        """QD=16 parallel gap-bridged NVMe Direct-I/O pread + Metal dequantization for sorted unique block IDs."""
        recs = self.read_kv_blocks_raw(blk_ids)
        return self.dequant_kv_recs(recs)

    def update_hot(self, k_new: mx.array, v_new: mx.array, new_offset: int) -> None:
        if self.hot_k is None:
            comb_k, comb_v = k_new, v_new
        else:
            comb_k = mx.concatenate([self.hot_k, k_new], axis=2)
            comb_v = mx.concatenate([self.hot_v, v_new], axis=2)
        tot = int(comb_k.shape[2])
        if tot > self.hot_window:
            self.hot_k = mx.contiguous(comb_k[:, :, -self.hot_window :, :])
            self.hot_v = mx.contiguous(comb_v[:, :, -self.hot_window :, :])
            self.hot_start = new_offset - self.hot_window
        else:
            self.hot_k = mx.contiguous(comb_k)
            self.hot_v = mx.contiguous(comb_v)
            self.hot_start = new_offset - tot
        mx.eval(self.hot_k, self.hot_v)


class HorizonQwen4Attention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around Qwen4's full_attention Attention module."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self._orig = orig_attn
        self._large_chunk_calls: int = 0
        self._tile_size: int = 128
        self._tile_threshold: int = 8192

    def set_dtype(self, dtype: mx.Dtype, predicate=None):
        super().set_dtype(dtype, predicate=predicate)
        if hasattr(self._orig, "set_dtype"):
            self._orig.set_dtype(dtype, predicate=predicate)
        return self

    @staticmethod
    def _run_sparse_attention_safe(
        attn: nn.Module,
        q: mx.array,
        k_cmp: mx.array,
        v_cmp: mx.array,
        tok_mx: mx.array,
        val_mx: mx.array,
    ) -> mx.array:
        """Exact sparse attention with contiguous query slices (guards MLX 0.33 non-contig SDPA stride bug)."""
        k_c = k_cmp.astype(q.dtype) if k_cmp.dtype != q.dtype else k_cmp
        v_c = v_cmp.astype(q.dtype) if v_cmp.dtype != q.dtype else v_cmp
        tok_clean = mx.where(val_mx, tok_mx, 0)
        if q.shape[2] > 1 and getattr(attn, "sparse_prefill_fused", False) and not attn.training:
            try:
                from mlx_lm.kernels import sparse_attention as _sa

                idx = mx.where(val_mx, tok_clean, -1).squeeze(0)
                out = _sa.indexed_attention(
                    mx.contiguous(q.squeeze(0)),
                    mx.contiguous(k_c.squeeze(0)),
                    mx.contiguous(v_c.squeeze(0)),
                    idx,
                    attn.scale,
                )
                if out is not None:
                    return out[None]
            except Exception:
                pass
        B, H, S, _ = q.shape
        G = H // attn.n_kv_heads
        outs = []
        q_blk = 64
        for s0 in range(0, S, q_blk):
            s1 = min(S, s0 + q_blk)
            idx = tok_clean[0, s0:s1]
            if outs:
                idx = mx.depends(idx, outs[-1])
            mask = val_mx[0, s0:s1, None, None]
            out_g = []
            for g in range(attn.n_kv_heads):
                kg = mx.take(k_c[0, g], idx, axis=0)[:, None]
                vg = mx.take(v_c[0, g], idx, axis=0)[:, None]
                qg = mx.contiguous(q[0, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2))[:, None]
                out_g.append(
                    mx.fast.scaled_dot_product_attention(
                        qg, kg, vg, scale=attn.scale, mask=mask
                    )
                )
            outs.append(mx.concatenate(out_g, axis=2)[:, 0])
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None]

    def _score_indexer_sbox(
        self,
        indexer: nn.Module,
        q_i: mx.array,        # (1, H_idx, S, idx_dim) float32
        cache: HorizonQwen4LayerCache,
        offset: int,
        S: int,
        top_sboxes: int = 320,
        q_chunk: int = 128,
    ) -> tuple[mx.array, mx.array]:
        """2-Level Hierarchical Super-Box QSAIndexer for S == 1 decode refreshes (fp32 sound UB)."""
        r = indexer.compress_ratio
        n_blocks = cache.n_blocks
        n_sb = cache.n_sboxes
        SB = cache.sbox_size
        k_top = min(indexer.block_topk, n_blocks)
        inv_sq = 1.0 / math.sqrt(indexer.head_dim)

        if S > 16:
            q_idx_s = np.linspace(0, S - 1, 16, dtype=np.int32)
            q_sb = mx.take(q_i, mx.array(q_idx_s), axis=2)
        else:
            q_sb = q_i
        # Sound float32 upper-bound arithmetic with Higham Cauchy-Schwarz rounding margin
        q_sb_f = q_sb.astype(mx.float32)
        q_pos = mx.maximum(q_sb_f, 0.0)
        q_neg = mx.minimum(q_sb_f, 0.0)
        q_l2 = mx.sqrt(mx.sum(q_sb_f * q_sb_f, axis=-1, keepdims=True))  # (1, H_idx, Sq, 1)
        c_d = float((indexer.head_dim + 4) * (2.0 ** -22))

        srecs = cache.read_sbox_range(0, n_sb)
        bmin = mx.array(srecs["bmin"]).astype(mx.float32)
        bmax = mx.array(srecs["bmax"]).astype(mx.float32)
        bs = mx.array(srecs["bscale"]).astype(mx.float32)
        bmid = (bmin + bmax) * 0.5
        k_abs_max = mx.maximum(mx.abs(bmin), mx.abs(bmax))
        k_box_max_l2 = mx.sqrt(mx.sum(k_abs_max * k_abs_max, axis=-1))  # (n_sb,)

        ub_margin = c_d * (q_l2 * (k_box_max_l2 * bs)[None, None, None, :])
        ub_raw = (mx.matmul(q_pos, bmax.T) + mx.matmul(q_neg, bmin.T)) * bs[None, None, None, :] + ub_margin
        ub_sb = mx.maximum(ub_raw, 0.0).sum(axis=1) * inv_sq  # (1, Sq, n_sb)
        mid_raw = mx.matmul(q_sb_f, bmid.T) * bs[None, None, None, :]
        mid_sb = mx.maximum(mid_raw, 0.0).sum(axis=1) * inv_sq  # (1, Sq, n_sb)

        # Aggregate across Sq by max (preserves every strided query's peak super-boxes!)
        ub_agg = mx.max(ub_sb[0], axis=0)    # (n_sb,)
        mid_agg = mx.max(mid_sb[0], axis=0)  # (n_sb,)
        k_u = min(top_sboxes // 2, n_sb)
        k_m = min(top_sboxes - k_u, n_sb)
        iu = mx.argpartition(-ub_agg, k_u - 1)[:k_u] if k_u < n_sb else mx.arange(n_sb, dtype=mx.int32)
        im = mx.argpartition(-mid_agg, k_m - 1)[:k_m] if k_m < n_sb else mx.arange(n_sb, dtype=mx.int32)
        mx.eval(iu, im)

        # Always include sink super-boxes (tokens 0..2047) and local recency super-boxes
        sink_sbs = np.arange(0, min(8, n_sb), dtype=np.int32)
        loc_sb_lo = max(0, (offset // (r * SB)) - 4)
        loc_sbs = np.arange(loc_sb_lo, n_sb, dtype=np.int32)
        cand_sbs = np.unique(
            np.concatenate([sink_sbs, np.array(iu, dtype=np.int32), np.array(im, dtype=np.int32), loc_sbs])
        ).astype(np.int32)

        # Stage 2: Coalesced QD=16 NVMe pread of surviving 16 KiB super-boxes + exact fp32 QSAIndexer scoring!
        idx_recs, blk_ids = cache.read_idx_sboxes(cand_sbs)
        kb_parts = [mx.array(idx_recs["bk"]).astype(mx.float32)]
        col_parts = [mx.array(blk_ids, dtype=mx.int32)]
        if cache._sbox_tail_n > 0:
            t0_b = n_sb * SB
            kb_parts.append(mx.array(cache._sbox_tail[: cache._sbox_tail_n]).astype(mx.float32))
            col_parts.append(mx.arange(t0_b, t0_b + cache._sbox_tail_n, dtype=mx.int32))
        kb = kb_parts[0] if len(kb_parts) == 1 else mx.concatenate(kb_parts, axis=0)
        cols_1d = col_parts[0] if len(col_parts) == 1 else mx.concatenate(col_parts, axis=0)
        kb_t = kb[None, None].swapaxes(-1, -2)

        ids_parts: list[mx.array] = []
        best_parts: list[mx.array] = []
        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            q_sl = q_i[:, :, s0:s1, :]
            sc = mx.matmul(q_sl, kb_t)
            sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq  # (1, qs, cand_cnt)
            n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
            sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
            cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
            k_c = min(k_top, int(sc.shape[-1]))
            if k_c >= int(sc.shape[-1]):
                best_p, ids_p = sc, cols
            else:
                top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
                best_p = mx.take_along_axis(sc, top, axis=-1)
                ids_p = mx.take_along_axis(cols, top, axis=-1)
            mx.eval(best_p, ids_p)
            best_parts.append(best_p)
            ids_parts.append(ids_p)

        ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
        best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
        return ids_out, best_out

    def _score_indexer_streaming(
        self,
        indexer: nn.Module,
        q_i: mx.array,        # (1, H_idx, S, idx_dim) float32
        cache: HorizonQwen4LayerCache,
        offset: int,
        S: int,
        chunk_blocks: int = 32768,
        q_chunk: int = 128,
    ) -> tuple[mx.array, mx.array]:
        """QSAIndexer scoring streamed directly from NVMe idx.blk in O(1) GPU RAM.

        - Exact full-scan scoring for ALL `S > 1` chunks (prefill and multi-token user prompts)
          and for `S == 1` up to ~102K tokens (`n_sboxes <= 400`).
        - Approximate fixed-budget (`top_sboxes=256`) Level-2 B=64 Super-Box pruning
          (`_score_indexer_sbox`) for `S == 1` live decode refreshes above ~102K tokens
          (`n_sboxes > 400`), reducing NVMe idx reads 12x-16x with sound float32 upper bounds.
        """
        if cache.n_sboxes > 400 and S == 1:
            return self._score_indexer_sbox(
                indexer, q_i, cache, offset, S=S,
                top_sboxes=256,
                q_chunk=q_chunk,
            )
        r = indexer.compress_ratio
        n_blocks = cache.n_blocks
        k_top = min(indexer.block_topk, n_blocks)
        inv_sq = 1.0 / math.sqrt(indexer.head_dim)

        # Keep transient score tensor strictly O(1) (~32 MiB) by chunking S along q_chunk=128
        best_parts: list[mx.array | None] = [None] * ((S + q_chunk - 1) // q_chunk)
        ids_parts: list[mx.array | None] = [None] * len(best_parts)

        for b0 in range(0, n_blocks, chunk_blocks):
            b1 = min(b0 + chunk_blocks, n_blocks)
            recs = cache.read_idx_range(b0, b1)
            kb = mx.array(recs["bk"]).astype(mx.float32)                  # (cnt, Di) exact fp16->fp32
            kb_t = kb[None, None].swapaxes(-1, -2)                        # (1, 1, Di, cnt)
            cols_1d = mx.arange(b0, b1, dtype=mx.int32)

            for qi_idx, s0 in enumerate(range(0, S, q_chunk)):
                s1 = min(s0 + q_chunk, S)
                q_sl = q_i[:, :, s0:s1, :]
                sc = mx.matmul(q_sl, kb_t)
                sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq             # (1, qs, cnt)
                n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
                if (offset + s0 + 1) < (b1 * r):
                    sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
                cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
                if best_parts[qi_idx] is not None:
                    sc = mx.concatenate([best_parts[qi_idx], sc], axis=-1)
                    cols = mx.concatenate([ids_parts[qi_idx], cols], axis=-1)
                k_c = min(k_top, int(sc.shape[-1]))
                if k_c >= int(sc.shape[-1]):
                    best_parts[qi_idx], ids_parts[qi_idx] = sc, cols
                else:
                    top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
                    best_parts[qi_idx] = mx.take_along_axis(sc, top, axis=-1)
                    ids_parts[qi_idx] = mx.take_along_axis(cols, top, axis=-1)
                mx.eval(best_parts[qi_idx], ids_parts[qi_idx])

        ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
        best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
        return ids_out, best_out  # (1, S, k_top)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonQwen4LayerCache):
            return self._orig(x, mask=mask, cache=cache)

        attn = self._orig
        indexer = attn.indexer
        B, S, _ = x.shape
        assert B == 1, "HorizonQwen4Attention currently expects B=1"
        r = indexer.compress_ratio
        offset = cache.offset

        # 1. Standard Qwen4 Q/K/V + output gate + QK-norm + partial RoPE (exact frozen weights!)
        q, gate = mx.split(attn.q_proj(x).reshape(1, S, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, S, -1)
        q = attn.q_norm(q).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x).reshape(1, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = attn.v_proj(x).reshape(1, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)

        # 2. Indexer projections + update 4-token blocks into NVMe Direct-I/O L4!
        qk_idx = indexer.index_qk_proj(x)
        split = indexer.n_heads * indexer.head_dim
        q_idx = qk_idx[..., :split].reshape(1, S, indexer.n_heads, indexer.head_dim)
        raw_k_idx = qk_idx[..., split:].reshape(1, S, indexer.head_dim)

        all_raw_idx = raw_k_idx if cache.idx_tail is None else mx.concatenate([cache.idx_tail, raw_k_idx], axis=1)
        all_k_tail = k if cache.kv_tail_k is None else mx.concatenate([cache.kv_tail_k, k], axis=2)
        all_v_tail = v if cache.kv_tail_v is None else mx.concatenate([cache.kv_tail_v, v], axis=2)

        L_tot = int(all_raw_idx.shape[1])
        n_new_blks = L_tot // r
        rem = L_tot % r

        if n_new_blks > 0:
            n_fl = n_new_blks * r
            pooled = all_raw_idx[:, :n_fl].reshape(1, n_new_blks, r, indexer.head_dim).astype(mx.float32).mean(axis=2).astype(raw_k_idx.dtype)
            # Exact block RoPE: block b gets angle b * r (identical to QSAIndexer.block_rope!)
            blk_keys = indexer.block_rope(indexer.k_layernorm(pooled), offset=cache.n_blocks)
            cache.append_blocks(all_k_tail[:, :, :n_fl, :], all_v_tail[:, :, :n_fl, :], blk_keys)

        if rem > 0:
            cache.idx_tail = mx.contiguous(all_raw_idx[:, n_new_blks * r :, :])
            cache.kv_tail_k = mx.contiguous(all_k_tail[:, :, n_new_blks * r :, :])
            cache.kv_tail_v = mx.contiguous(all_v_tail[:, :, n_new_blks * r :, :])
        else:
            cache.idx_tail = None
            cache.kv_tail_k = None
            cache.kv_tail_v = None

        kv_len = offset + S
        cache.update_hot(k, v, kv_len)
        cache.offset = kv_len

        # 3. Attention dispatch!
        # Case A: Entire prefix fits inside token_budget (first 2,048 tokens) -> dense exact causal SDPA!
        if kv_len <= indexer.token_budget:
            blks_all = np.arange(cache.n_blocks, dtype=np.int32)
            k_all, v_all = cache.read_kv_blocks(blks_all)
            if cache.kv_tail_k is not None:
                k_all = mx.concatenate([k_all, cache.kv_tail_k], axis=2)
                v_all = mx.concatenate([v_all, cache.kv_tail_v], axis=2)
            k_all = k_all.astype(q.dtype) if k_all.dtype != q.dtype else k_all
            v_all = v_all.astype(q.dtype) if v_all.dtype != q.dtype else v_all
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=attn.scale, mask="causal" if S > 1 else None
            )
            out = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
            return attn.o_proj(out * mx.sigmoid(gate))

        # Case B: Single-token decode (S == 1) with NVMe L4 working-set caching for fast flat tok/s!
        if S == 1:
            if (
                cache._dec_k is None
                or cache._dec_age >= cache.refresh_interval
                or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window
            ):
                cache._refresh_count += 1
                q_i = indexer.rope(indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
                ids, best = self._score_indexer_streaming(indexer, q_i, cache, offset, S=1)
                # Filter valid picked blocks (best > -inf) + ensure recent local context blocks are always present
                ids_np = np.array(ids[0, 0], dtype=np.int32)
                best_np = np.array(best[0, 0], dtype=np.float32)
                picked_blks = ids_np[np.isfinite(best_np) & (ids_np >= 0) & (ids_np < cache.n_blocks)]
                loc_blks = np.arange(max(0, cache.n_blocks - 16), cache.n_blocks, dtype=np.int32)
                u_blks = np.unique(np.concatenate([picked_blks, loc_blks])).astype(np.int32)
                k_pg, v_pg = cache.read_kv_blocks(u_blks)
                # Include any trailing partial block up to current token
                if cache.kv_tail_k is not None:
                    k_pg = mx.concatenate([k_pg, cache.kv_tail_k], axis=2)
                    v_pg = mx.concatenate([v_pg, cache.kv_tail_v], axis=2)
                cache._dec_k = mx.contiguous(k_pg)
                cache._dec_v = mx.contiguous(v_pg)
                cache._dec_max_pos = kv_len - 1
                cache._dec_age = 0
                k_att, v_att = cache._dec_k, cache._dec_v
            else:
                # Zero NVMe I/O! Attend to cached 2,048 L4 working-set tokens + newly generated tokens in hot window!
                n_new_since = kv_len - 1 - cache._dec_max_pos
                if n_new_since > 0 and cache.hot_k is not None:
                    k_att = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new_since:, :]], axis=2)
                    v_att = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new_since:, :]], axis=2)
                else:
                    k_att, v_att = cache._dec_k, cache._dec_v
            cache._dec_age += 1
            k_att = k_att.astype(q.dtype) if k_att.dtype != q.dtype else k_att
            v_att = v_att.astype(q.dtype) if v_att.dtype != q.dtype else v_att
            out = mx.fast.scaled_dot_product_attention(q, k_att, v_att, scale=attn.scale, mask=None)
            out = out.transpose(0, 2, 1, 3).reshape(1, 1, -1)
            return attn.o_proj(out * mx.sigmoid(gate))

        # Case C: Chunked prefill / user prompt (S > 1, kv_len > token_budget):
        # Strictly causal per-query exact QSAIndexer selection with ZERO cross-token block eviction!
        # Whenever a large chunk's unique KV block union exceeds 2,560 blocks, tile S into
        # independent query sub-tiles so EVERY query retains 100% of its own top-512 blocks
        # (guaranteed suffix-invariant: future tokens in the chunk NEVER affect earlier queries!).
        cache._dec_k = None
        cache._dec_v = None
        q_i = indexer.rope(indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
        ids, best = self._score_indexer_streaming(indexer, q_i, cache, offset, S=S)
        n_complete = (offset + 1 + mx.arange(S, dtype=mx.int32)) // r

        ids_full = mx.concatenate([ids, n_complete[None, :, None]], axis=-1)  # (1, S, k_top + 1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), dtype=mx.bool_)], axis=-1)
        mx.eval(ids_full, picked, best)

        ids_np = np.array(ids_full[0], dtype=np.int32)    # (S, k_top + 1)
        pick_np = np.array(picked[0], dtype=np.bool_)     # (S, k_top + 1)
        best_np = np.array(best[0], dtype=np.float32)     # (S, k_top)
        valid_complete = pick_np & (ids_np >= 0) & (ids_np < cache.n_blocks)
        u_blks_all = np.unique(ids_np[valid_complete]).astype(np.int32)

        # Build decode priming set for prompt prefills (S <= 256) using ONLY token -1's exact top-512 blocks
        dec_prime_blks: Optional[np.ndarray] = None
        if S <= 256 and cache.n_blocks > 0:
            last_ids = ids_np[-1][valid_complete[-1]]
            loc_blks = np.arange(max(0, cache.n_blocks - 16), cache.n_blocks, dtype=np.int32)
            row_sc = best_np[-1]
            row_id = ids_np[-1, : best_np.shape[1]]
            vr = np.isfinite(row_sc) & (row_id >= 0) & (row_id < cache.n_blocks)
            if np.any(vr):
                top32 = row_id[vr][np.argsort(-row_sc[vr])[:32]]
                next_blks = np.clip(top32 + 1, 0, cache.n_blocks - 1).astype(np.int32)
                dec_prime_blks = np.unique(np.concatenate([last_ids, next_blks, loc_blks])).astype(np.int32)
            else:
                dec_prime_blks = np.unique(np.concatenate([last_ids, loc_blks])).astype(np.int32)

        ar = np.arange(r, dtype=np.int32)[None, None, :]

        def _eval_query_tile(
            t0: int,
            t1: int,
            extra_blks: Optional[np.ndarray] = None,
            preloaded: Optional[tuple[np.ndarray, np.ndarray]] = None,
        ):
            ts_len = t1 - t0
            t_ids = ids_np[t0:t1]
            t_pick = pick_np[t0:t1]
            t_vc = valid_complete[t0:t1]
            u_t = np.unique(t_ids[t_vc]).astype(np.int32)
            if extra_blks is not None and extra_blks.size > 0:
                u_t = np.unique(np.concatenate([u_t, extra_blks])).astype(np.int32)
            if preloaded is not None:
                all_ids, all_recs = preloaded
                k_c, v_c = cache.dequant_kv_recs(all_recs[np.searchsorted(all_ids, u_t)])
            else:
                k_c, v_c = cache.read_kv_blocks(u_t)
            if cache.kv_tail_k is not None:
                k_c = mx.concatenate([k_c, cache.kv_tail_k], axis=2)
                v_c = mx.concatenate([v_c, cache.kv_tail_v], axis=2)
            c_len = int(k_c.shape[2])
            u_l = int(u_t.shape[0])
            pos_u = np.searchsorted(u_t, np.clip(t_ids, 0, max(0, cache.n_blocks - 1)))
            is_tail = t_ids == cache.n_blocks
            loc_b = np.where(is_tail, u_l, pos_u).astype(np.int32)
            g_tok = (t_ids[:, :, None] * r + ar).reshape(ts_len, -1)
            l_tok = (loc_b[:, :, None] * r + ar).reshape(ts_len, -1)
            qp = np.arange(offset + t0, offset + t1, dtype=np.int32)[:, None]
            v_tok = np.repeat(t_pick, r, axis=-1) & (g_tok <= qp) & (l_tok < c_len)
            l_safe = np.where(v_tok, np.clip(l_tok, 0, max(0, c_len - 1)), 0).astype(np.int32)
            o_tile = self._run_sparse_attention_safe(
                attn,
                q[:, :, t0:t1, :],
                k_c,
                v_c,
                mx.array(l_safe[None]),
                mx.array(v_tok[None]),
            )
            return o_tile, u_t, k_c, v_c, c_len, u_l

        if S > self._tile_size and u_blks_all.size > self._tile_threshold:
            # Read full exact union ONCE from NVMe into a single preallocated int8 buffer,
            # then dequantize + attend in causal sub-tiles and release immediately
            # to prevent variable-sized Metal buffer cache fragmentation at deep contexts!
            all_fetch = u_blks_all
            if dec_prime_blks is not None and dec_prime_blks.size > 0:
                all_fetch = np.unique(np.concatenate([u_blks_all, dec_prime_blks])).astype(np.int32)
            recs_all = cache.read_kv_blocks_raw(all_fetch)
            preloaded = (all_fetch, recs_all)
            tile_sz = self._tile_size
            tile_outs: list[mx.array] = []
            last_tile_pack = None
            for t0 in range(0, S, tile_sz):
                t1 = min(t0 + tile_sz, S)
                ex = dec_prime_blks if (t1 == S and dec_prime_blks is not None) else None
                ot, u_t, k_c, v_c, c_len, u_l = _eval_query_tile(t0, t1, extra_blks=ex, preloaded=preloaded)
                mx.eval(ot)
                tile_outs.append(ot)
                if t1 == S:
                    last_tile_pack = (u_t, k_c, v_c, c_len, u_l)
                else:
                    del k_c, v_c
            del preloaded, recs_all
            out = mx.concatenate(tile_outs, axis=2)
            assert last_tile_pack is not None
            u_blks, k_cmp, v_cmp, cmp_len, u_len = last_tile_pack
        else:
            out, u_blks, k_cmp, v_cmp, cmp_len, u_len = _eval_query_tile(0, S, extra_blks=dec_prime_blks)

        # Prime the S==1 decode working set with token -1's EXACT top-512 blocks (zero cross-token dilution!)
        if S <= 256 and cmp_len > 0 and dec_prime_blks is not None and dec_prime_blks.size > 0:
            q_loc_b = np.searchsorted(u_blks, dec_prime_blks)
            q_loc_t = (q_loc_b[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1)
            q_loc_t = q_loc_t[q_loc_t < u_len * r]
            if cache.kv_tail_k is not None:
                tail_t = np.arange(u_len * r, cmp_len, dtype=np.int32)
                q_loc_t = np.concatenate([q_loc_t, tail_t])
            u_loc = mx.array(np.unique(q_loc_t).astype(np.int32))
            k_dec = mx.contiguous(mx.take(k_cmp, u_loc, axis=2))
            v_dec = mx.contiguous(mx.take(v_cmp, u_loc, axis=2))
            mx.eval(k_dec, v_dec)
            cache._dec_k = k_dec
            cache._dec_v = v_dec
            cache._dec_max_pos = kv_len - 1
            cache._dec_age = 0

        out = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
        res = attn.o_proj(out * mx.sigmoid(gate))
        if S > 256 and u_blks_all.size > 4096:
            self._large_chunk_calls += 1
            if self._large_chunk_calls % 4 == 0:
                mx.eval(res)
                mx.clear_cache()
        return res


def register_qwen4_mlx() -> bool:
    """Register qwen4_moe / qwen4_moe_text -> qwen4_exp in mlx_lm MODEL_REMAPPING if available."""
    try:
        from mlx_lm.models import MODEL_REMAPPING
    except ImportError:
        return False

    MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    MODEL_REMAPPING.setdefault("qwen4_moe_text", "qwen4_exp")
    return True


def patch_qwen4_with_horizonkv(model: nn.Module) -> int:
    """Wrap all full_attention layers of a loaded Qwen4Exp model with HorizonQwen4Attention (zero weight copy)."""
    patched = 0
    for layer in model.layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            if not isinstance(layer.self_attn, HorizonQwen4Attention):
                layer.self_attn = HorizonQwen4Attention(layer.self_attn)
            patched += 1
    return patched


def make_qwen4_horizonkv_cache(
    model: nn.Module,
    disk_dir: Optional[Path] = None,
    hot_window: int = 512,
    refresh_interval: int = 16,
) -> list[Any]:
    """Create a complete Qwen4 cache list: ArraysCache on linear layers, HorizonQwen4LayerCache on full_attention."""
    from mlx_lm.models.cache import ArraysCache

    caches = []
    args = model.args.text
    for li, layer in enumerate(model.layers):
        if layer.layer_type == "full_attention":
            dp = (Path(disk_dir) / f"L{li:02d}") if disk_dir is not None else None
            caches.append(
                HorizonQwen4LayerCache(
                    n_kv_heads=args.num_key_value_heads,
                    head_dim=args.head_dim,
                    idx_dim=args.indexer_head_dim,
                    compress_ratio=args.indexer_compress_ratio,
                    disk_path=dp,
                    hot_window=hot_window,
                    refresh_interval=refresh_interval,
                )
            )
        else:
            caches.append(ArraysCache(2 if layer.ple is None else 4))
    return caches


def snapshot_qwen4_cache(caches: list[Any]) -> list[Any]:
    """Lightweight fork of Qwen4 linear+HorizonKV caches for probing multiple questions on 1 prefill."""
    from mlx_lm.models.cache import ArraysCache

    out = []
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            out.append(c.snapshot())
        elif isinstance(c, ArraysCache):
            nc = ArraysCache(len(c.cache))
            nc.cache = [mx.contiguous(x) if x is not None else None for x in c.cache]
            if hasattr(c, "lengths") and c.lengths is not None:
                nc.lengths = mx.contiguous(c.lengths)
            if hasattr(c, "left_padding") and c.left_padding is not None:
                nc.left_padding = mx.contiguous(c.left_padding)
            out.append(nc)
        else:
            out.append(copy.deepcopy(c))
    return out


def qwen4_cache_stats(caches: list[Any]) -> dict[str, float]:
    """Honest byte breakdown of Qwen4 + HorizonKV state (hot KV, decode working set, total active KV, SSM, L4)."""
    hot_gpu = 0
    ws_gpu = 0
    lin_gpu = 0
    l4_host = 0
    l4_disk = 0
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            hot_gpu += c.hot_kv_bytes()
            ws_gpu += c.working_set_bytes()
            l4_host += c.host_bytes()
            l4_disk += c.disk_bytes()
        elif hasattr(c, "nbytes"):
            lin_gpu += int(c.nbytes)
        elif hasattr(c, "cache"):
            for x in c.cache:
                if hasattr(x, "nbytes"):
                    lin_gpu += int(x.nbytes)
    full_gpu = hot_gpu + ws_gpu
    return {
        "hot_attn_gpu_kv_mib": round(hot_gpu / (1024**2), 2),
        "decode_kv_mib": round(ws_gpu / (1024**2), 2),
        "working_set_gpu_kv_mib": round(ws_gpu / (1024**2), 2),
        "full_attn_gpu_kv_mib": round(full_gpu / (1024**2), 2),
        "linear_ssm_gpu_mib": round(lin_gpu / (1024**2), 2),
        "total_gpu_state_mib": round((full_gpu + lin_gpu) / (1024**2), 2),
        "l4_host_mib": round(l4_host / (1024**2), 4),
        "l4_nvme_mib": round(l4_disk / (1024**2), 2),
    }


def save_qwen4_session(
    caches: list[Any],
    session_dir: Path,
    model_id: str = "",
) -> Path:
    """Persist a self-contained, immutable Qwen4 + HorizonKV NVMe L4 session with lossless bf16 bits.

    Copies exact prefixes of `.kv`, `.idx`, and `.sbox` into `session_dir/L{li:02d}.*`, fsyncs all
    files, and atomically writes `state.npz` (including `_dec_k`/`_dec_v`/`_dec_age` for exact
    mid-decode resume parity) + `meta.json` with config/model fingerprint.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    layers_meta: list[dict[str, Any]] = []
    full_attn_specs: list[dict[str, Any]] = []

    for li, c in enumerate(caches):
        if isinstance(c, HorizonQwen4LayerCache):
            if not c.is_disk:
                raise ValueError("save_qwen4_session requires disk-backed HorizonQwen4LayerCache (disk_dir != None)")
            rel_prefix = f"L{li:02d}"
            dst_base = sdir / rel_prefix
            kv_dst = Path(f"{dst_base}.kv")
            idx_dst = Path(f"{dst_base}.idx")
            sbox_dst = Path(f"{dst_base}.sbox")
            base_n = c._base_n_blocks if c._readonly_base else c.n_blocks
            ov_n = c.n_blocks - base_n
            ov_kv_b = c._ov_kv[:ov_n].tobytes() if (ov_n > 0 and c._ov_kv is not None) else None
            ov_idx_b = c._ov_idx[:ov_n].tobytes() if (ov_n > 0 and c._ov_idx is not None) else None
            _copy_exact_prefix(c._kv_fd, kv_dst, base_n * c._kv_bytes, overlay=ov_kv_b)
            _copy_exact_prefix(c._idx_fd, idx_dst, base_n * c._idx_bytes, overlay=ov_idx_b)
            base_sb = c._base_n_sboxes if c._readonly_base else c.n_sboxes
            ov_sb = c.n_sboxes - base_sb
            ov_sb_b = c._ov_sbox[:ov_sb].tobytes() if (ov_sb > 0 and c._ov_sbox is not None) else None
            sbox_base_bytes = (base_sb * c._sbox_bytes) if (c._sbox_fd >= 0 and base_sb > 0) else 0
            _copy_exact_prefix(c._sbox_fd, sbox_dst, sbox_base_bytes, overlay=ov_sb_b)
            meta_l: dict[str, Any] = {
                "type": "hkv_full_attn",
                "layer_idx": li,
                "offset": int(c.offset),
                "n_blocks": int(c.n_blocks),
                "n_sboxes": int(c.n_sboxes),
                "sbox_size": int(c.sbox_size),
                "sbox_tail_n": int(c._sbox_tail_n),
                "hot_start": int(c.hot_start),
                "n_kv_heads": int(c.n_kv_heads),
                "head_dim": int(c.head_dim),
                "idx_dim": int(c.idx_dim),
                "compress_ratio": int(c.r),
                "hot_window": int(c.hot_window),
                "refresh_interval": int(c.refresh_interval),
                "dtype": str(c.dtype),
                "dec_max_pos": int(c._dec_max_pos),
                "dec_age": int(c._dec_age),
                "rel_disk_prefix": rel_prefix,
            }
            full_attn_specs.append(
                {
                    "layer_idx": li,
                    "n_kv_heads": int(c.n_kv_heads),
                    "head_dim": int(c.head_dim),
                    "idx_dim": int(c.idx_dim),
                    "r": int(c.r),
                }
            )
            if c._sbox_tail_n > 0:
                arrays[f"L{li:02d}_sbox_tail"] = c._sbox_tail[: c._sbox_tail_n].copy()
            for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                arr = getattr(c, attr)
                if arr is not None:
                    np_arr, dt_s = _mx_to_lossless_np(arr)
                    arrays[f"L{li:02d}_{attr}"] = np_arr
                    meta_l[f"has_{attr}"] = True
                    meta_l[f"dtype_{attr}"] = dt_s
            layers_meta.append(meta_l)
        elif hasattr(c, "cache"):
            meta_l = {"type": "linear_arrays", "layer_idx": li, "n_slots": len(c.cache)}
            for si, x in enumerate(c.cache):
                if x is not None:
                    np_arr, dt_s = _mx_to_lossless_np(x)
                    arrays[f"L{li:02d}_s{si}"] = np_arr
                    meta_l[f"slot_{si}_dtype"] = dt_s
            layers_meta.append(meta_l)
        else:
            layers_meta.append({"type": "other", "layer_idx": li})

    tmp_npz = sdir / f".state.tmp_{uuid.uuid4().hex[:8]}.npz"
    with open(tmp_npz, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp_npz), str(sdir / "state.npz"))

    payload = {
        "version": 2,
        "format": "horizonkv_qwen4_session",
        "model_id": model_id,
        "fingerprint": {
            "num_layers": len(caches),
            "full_attn_layers": full_attn_specs,
        },
        "layers": layers_meta,
    }
    tmp_meta = sdir / f".meta.tmp_{uuid.uuid4().hex[:8]}.json"
    with open(tmp_meta, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp_meta), str(sdir / "meta.json"))
    _fsync_dir(sdir)
    return sdir


def load_qwen4_session(
    session_dir: Path,
    refresh_interval: Optional[int] = None,
    expected_model_id: Optional[str] = None,
) -> list[Any]:
    """Re-open a self-contained persisted Qwen4 + HorizonKV NVMe L4 session immutably (O_RDONLY + overlay)."""
    from mlx_lm.models.cache import ArraysCache

    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text())
    if expected_model_id and meta.get("model_id") and meta["model_id"] != expected_model_id:
        raise ValueError(
            f"Session model_id mismatch: saved={meta['model_id']!r}, expected={expected_model_id!r}"
        )
    caches: list[Any] = []
    try:
        with np.load(sdir / "state.npz") as npz:
            for lm in meta["layers"]:
                li = int(lm["layer_idx"])
                if lm["type"] == "hkv_full_attn":
                    if "rel_disk_prefix" in lm:
                        dp = sdir / lm["rel_disk_prefix"]
                    else:
                        dp = Path(lm["disk_path"])
                    saved_ri = int(lm.get("refresh_interval", 32))
                    eff_ri = saved_ri if refresh_interval is None else max(1, int(refresh_interval))
                    dt_s = lm.get("dtype", "bfloat16")
                    dt_mx = mx.bfloat16 if "bfloat16" in dt_s else (mx.float16 if "float16" in dt_s else mx.float32)
                    c = HorizonQwen4LayerCache(
                        n_kv_heads=int(lm["n_kv_heads"]),
                        head_dim=int(lm["head_dim"]),
                        idx_dim=int(lm["idx_dim"]),
                        compress_ratio=int(lm["compress_ratio"]),
                        disk_path=None,  # attach existing fds O_RDONLY without O_TRUNC!
                        hot_window=int(lm["hot_window"]),
                        refresh_interval=eff_ri,
                        dtype=dt_mx,
                        unlink_on_close=False,
                    )
                    caches.append(c)
                    _ensure_nofile(4096)
                    c.disk_path = dp
                    c._kv_file = Path(f"{dp}.kv")
                    c._idx_file = Path(f"{dp}.idx")
                    c._sbox_file = Path(f"{dp}.sbox")
                    c.offset = int(lm["offset"])
                    c.n_blocks = int(lm["n_blocks"])
                    c.sbox_size = int(lm.get("sbox_size", c.sbox_size))
                    if c._sbox_tail.shape[0] != c.sbox_size:
                        c._sbox_tail = np.empty((c.sbox_size, c.idx_dim), dtype=np.float16)

                    if not c._kv_file.exists() or not c._idx_file.exists():
                        raise ValueError(f"Missing .kv or .idx file for layer {li} at {dp}")
                    need_kv = c.n_blocks * c._kv_bytes
                    need_idx = c.n_blocks * c._idx_bytes
                    actual_kv = c._kv_file.stat().st_size
                    actual_idx = c._idx_file.stat().st_size
                    if actual_kv < need_kv:
                        raise ValueError(
                            f"Truncated .kv file for layer {li}: {actual_kv} < {need_kv} bytes"
                        )
                    if actual_idx < need_idx:
                        raise ValueError(
                            f"Truncated .idx file for layer {li}: {actual_idx} < {need_idx} bytes"
                        )

                    # Open saved session files strictly O_RDONLY so persisted sessions remain 100% immutable!
                    c._kv_fd = os.open(str(c._kv_file), os.O_RDONLY)
                    c._idx_fd = os.open(str(c._idx_file), os.O_RDONLY)
                    _enable_nocache(c._kv_fd)
                    _enable_nocache(c._idx_fd)
                    c._readonly_base = True
                    c._base_n_blocks = c.n_blocks

                    saved_n_sboxes = int(lm.get("n_sboxes", 0))
                    saved_tail_n = int(lm.get("sbox_tail_n", 0))
                    tail_key = f"L{li:02d}_sbox_tail"
                    tail_ok = (saved_tail_n == 0) or (
                        tail_key in npz and npz[tail_key].shape == (saved_tail_n, c.idx_dim)
                    )
                    sbox_invariant_ok = (
                        0 <= saved_tail_n < c.sbox_size
                        and saved_n_sboxes * c.sbox_size + saved_tail_n == c.n_blocks
                        and tail_ok
                        and c._sbox_file.exists()
                        and (saved_n_sboxes == 0 or c._sbox_file.stat().st_size >= saved_n_sboxes * c._sbox_bytes)
                    )
                    if sbox_invariant_ok:
                        c.n_sboxes = saved_n_sboxes
                        c._base_n_sboxes = saved_n_sboxes
                        c._sbox_tail_n = saved_tail_n
                        c._sbox_fd = os.open(str(c._sbox_file), os.O_RDONLY)
                        _enable_nocache(c._sbox_fd)
                        if c._sbox_tail_n > 0:
                            c._sbox_tail[: c._sbox_tail_n] = npz[tail_key]
                    else:
                        # Cleanly rebuild .sbox + tail from .idx into in-memory overlay (zero mutation on disk!)
                        c._sbox_fd = -1
                        c._base_n_sboxes = 0
                        c.n_sboxes = 0
                        c._sbox_tail_n = 0
                        for b0 in range(0, c.n_blocks, 32768):
                            b1 = min(b0 + 32768, c.n_blocks)
                            recs = c.read_idx_range(b0, b1)
                            c._append_sbox_keys(recs["bk"])
                    c.hot_start = int(lm["hot_start"])
                    c._dec_max_pos = int(lm.get("dec_max_pos", -1))
                    c._dec_age = int(lm.get("dec_age", 0))
                    for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                        if lm.get(f"has_{attr}") and f"L{li:02d}_{attr}" in npz:
                            attr_dt = lm.get(f"dtype_{attr}", str(c.dtype))
                            setattr(c, attr, _np_to_lossless_mx(npz[f"L{li:02d}_{attr}"], attr_dt))
                elif lm["type"] == "linear_arrays":
                    ac = ArraysCache(int(lm["n_slots"]))
                    for si in range(int(lm["n_slots"])):
                        k = f"L{li:02d}_s{si}"
                        if k in npz:
                            dt_s = lm.get(f"slot_{si}_dtype", "")
                            ac.cache[si] = _np_to_lossless_mx(npz[k], dt_s)
                    caches.append(ac)
                else:
                    caches.append(None)
    except Exception:
        close_qwen4_cache(caches)
        raise
    return caches


def close_qwen4_cache(caches: list[Any]) -> None:
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            c.close()
