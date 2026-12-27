"""HorizonKV PyTorch GQA tiered attention backend (Windows / CPU / CUDA).

A portable re-implementation of the HorizonKV tiered KV-cache idea for standard
Grouped-Query-Attention (GQA) models - Llama, Qwen2/Qwen3, Mistral, and the
**Nanbeige4.3 Looped Transformer** family - in pure PyTorch, so it runs on
machines the MLX backends cannot reach (Windows laptops without GPUs).

Memory tiers per attention *stream* (a stream is one physical layer, or one
``(loop, layer)`` pair for looped models such as Nanbeige4.3-3B whose
``cache_layer_idx = loop_idx * n_layers + layer_idx``):

  * ``L0`` attention sinks (first ``n_sink`` tokens, fp32).
  * ``L1`` hot ring (last ``hot_window`` tokens, fp32).
  * ``L4`` cold store: complete ``B=16`` token blocks spilled as per-token
    symmetric ``int8`` + fp16 scales, either in host RAM (``nvme_dir=None``)
    or on disk via :mod:`horizonkv.xio` (positioned, binary-safe I/O with
    Windows emulation of ``os.pread``/``os.pwrite``).
  * DC-Box pruning (Quest ICML 2024 / ArkVale NeurIPS 2024, extended): per
    (block, kv-head) outward-rounded int8 ``[bmin, bmax]`` key bounding boxes
    with a dual-channel union (upper bound + midpoint centroid), Higham fp32
    Cauchy-Schwarz rounding margins, exact float32 rescoring of selected
    tokens, and a ``[-1..+4]`` block span expansion.  Streams are strictly
    chronological, so tier positions are disjoint by construction and no
    position map is required (``0 B`` extra host state).

Decode keeps a bounded cold working set refreshed every ``refresh_interval``
steps (attention = exact fp32 over sinks + selected cold tokens + hot ring).
With ``top_blocks_per_head=None`` (exact mode) every cold block is selected
and attention is numerically identical to stock full-KV attention over the
*dequantized int8* store; together with ``--kv-dtype fp32`` style parity
tests this is what the test suite asserts against eager attention.

``attach_hf_gqa(model)`` monkey-patches the ``forward`` of every GQA attention
module (delegating projections / QK-norm / RoPE to the frozen module itself,
so there are zero weight copies), and returns a runtime whose
``runtime.cache`` is a ``transformers`` ``Cache`` facade.  Generation is
driven by :func:`generate_hkv`, which performs chunked prefill + a sampling
loop with bounded peak memory (the same call pattern works with
``model.generate`` for standard greedy/sampling, but ``generate_hkv``
guarantees the chunking).

Limitations (matching upstream HKV semantics where applicable):
  * batch size 1, no padding, greedy/top-k/top-p sampling only (no beam search).
  * default fixed-budget block selection is *approximate* for very long
    contexts (upstream's streaming-prefill drift caveat applies); use
    ``top_blocks_per_head=None`` for exact-but-slow evaluation.
"""

from __future__ import annotations

import os
import sys
import time
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError("horizonkv.torch_gqa requires torch>=2.2") from e

try:
    from transformers.cache_utils import Cache as _HFCache
except ImportError as e:  # pragma: no cover
    raise ImportError("horizonkv.torch_gqa requires transformers>=4.45") from e

from . import boxmath
from . import xio

__all__ = [
    "HorizonGQAConfig",
    "TorchGQAStream",
    "HorizonTorchGQACache",
    "HorizonGQARuntime",
    "attach_hf_gqa",
    "detach_hf_gqa",
    "generate_hkv",
    "is_gqa_attention_module",
    "configure_cpu_threads",
    "coalesce_block_runs",
]


# --------------------------------------------------------------------------------------
# CPU speed setup (Windows laptops / no-GPU machines)
# --------------------------------------------------------------------------------------

_CPU_STATE: dict[str, Any] = {"threads": None, "flush_denormal": False}


def configure_cpu_threads(threads: Optional[int] = None, *, flush_denormal: bool = True) -> int:
    """Tune the torch CPU runtime for inference throughput.

    * ``torch.set_num_threads``: defaults to ``HKV_TORCH_THREADS`` / half the
      logical cores (hyper-threading usually hurts GEMM throughput, so the
      physical-core estimate ``os.cpu_count() // 2`` is the safe default).
    * ``torch.set_flush_denormal(True)``: flushes denormal floats to zero in
      SIMD paths - a measurable win for long softmax tails on x86 CPUs.

    Never raises; returns the configured intra-op thread count.
    """
    if threads is None or int(threads) <= 0:
        env = os.environ.get("HKV_TORCH_THREADS", "").strip()
        threads = int(env) if env.isdigit() and int(env) > 0 else 0
    if threads is None or int(threads) <= 0:
        logical = os.cpu_count() or 2
        threads = max(1, logical // 2)
    threads = int(threads)
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    if flush_denormal and not _CPU_STATE["flush_denormal"]:
        try:
            torch.set_flush_denormal(True)
            _CPU_STATE["flush_denormal"] = True
        except Exception:
            pass
    _CPU_STATE["threads"] = threads
    return threads


def coalesce_block_runs(blocks: Sequence[int]) -> list[tuple[int, int]]:
    """Merge an ascending block list into contiguous ``(start, count)`` runs.

    Exact-mode selections are contiguous by construction (``range``), and
    DC-Box hits cluster in spans, so one positional read per run cuts the
    syscall count by an order of magnitude - especially on Windows where
    each emulated ``pread`` is a lock-guarded ``lseek`` + ``read`` pair.
    """
    runs: list[tuple[int, int]] = []
    for b in blocks:
        if runs and b == runs[-1][0] + runs[-1][1]:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((b, 1))
    return runs


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass
class HorizonGQAConfig:
    """Tuning knobs for the tiered GQA engine (laptop-sized defaults).

    ``top_blocks_per_head=None`` selects *exact mode*: every cold block is
    fetched and attention matches stock full-KV attention over the int8
    store.  The bounded defaults (24 UB + 24 midpoint blocks per query head,
    512-token working set, refresh every 16 steps) follow upstream
    HorizonKV's decode semantics.
    """

    n_sink: int = 4
    hot_window: int = 256
    block_size: int = 16
    # DC-Box selection budgets (None => exact mode).
    top_blocks_per_head: Optional[int] = 24
    midpoint_blocks_per_head: int = 24
    top_tokens: int = 512
    # Prefill (S>1) chunking: per-tile candidate budget.
    prefill_tile: int = 64
    prefill_top_tokens: int = 2048
    # Decode working-set refresh cadence (steps between cold refreshes).
    refresh_interval: int = 16
    # Block span expansion on selected blocks (upstream default [-1..+4]).
    expand_lo: int = -1
    expand_hi: int = 4
    # Box scan chunk (blocks per iteration) for disk mode.
    box_scan_chunk: int = 4096


# --------------------------------------------------------------------------------------
# Per-stream tiered state
# --------------------------------------------------------------------------------------


class TorchGQAStream:
    """One stream's tiered KV state.

    Disjoint token ranges (chronological ingestion):

        [0, n_sink)                       -> L0 sinks
        [n_sink, hot_start) in B-blocks  -> L4 (int8 + fp16 scales, RAM/disk)
        [hot_start, offset)              -> L1 hot ring
        [offset, offset+S)               -> current queries

    L4 block ``b`` token ``i`` therefore has absolute position
    ``n_sink + b*B + i`` - no per-token position state is needed.
    """

    def __init__(
        self,
        key: int,
        num_kv_heads: int,
        num_query_heads: int,
        head_dim: int,
        *,
        cfg: HorizonGQAConfig,
        device: torch.device,
        nvme_dir: Optional[Path] = None,
        sliding_window: Optional[int] = None,
    ):
        self.key = int(key)
        self.hkv = int(num_kv_heads)
        self.hq = int(num_query_heads)
        self.d = int(head_dim)
        self.cfg = cfg
        self.device = device
        self.B = int(cfg.block_size)
        self.n_sink = int(cfg.n_sink)
        self.sliding_window = sliding_window  # exact windowed ring; no L4

        self._sink_k: Optional[torch.Tensor] = None  # (hkv, n_sink, d) fp32
        self._sink_v: Optional[torch.Tensor] = None
        self._n_sink = 0

        if sliding_window is not None:
            # windowed layers: the ring must hold window + largest prefill
            # chunk; stale tokens are dropped in append() (never spilled to
            # L4 - they are masked out of every query by construction).
            cap = int(sliding_window) + max(cfg.prefill_tile, cfg.hot_window, self.B)
        else:
            cap = cfg.hot_window + max(cfg.prefill_tile, self.B)
        self._cap = cap
        self._hot_k = torch.zeros(self.hkv, cap, self.d, device=device, dtype=torch.float32)
        self._hot_v = torch.zeros(self.hkv, cap, self.d, device=device, dtype=torch.float32)
        self._hot_start = 0  # absolute position of ring [0]
        self._hot_len = 0

        self.n_blocks = 0
        self.disk = bool(nvme_dir is not None) and self.sliding_window is None
        self._dir = Path(nvme_dir) if self.disk else None
        self._k_ram: list[np.ndarray] = []
        self._v_ram: list[np.ndarray] = []
        self._box_ram: list[np.ndarray] = []
        self._k_fd = self._v_fd = self._box_fd = -1
        # payload per block: int8 (hkv, B, d) + f16 scale (hkv, B, 1)
        self._blk_k_bytes = self.hkv * self.B * (self.d + 2)
        self._blk_v_bytes = self.hkv * self.B * (self.d + 2)
        # box record per block: bmin (hkv,d) i8 | bmax (hkv,d) i8 | bscale (hkv,) f16
        self._blk_box_bytes = self.hkv * (2 * self.d + 2)

        self._ws_k: Optional[torch.Tensor] = None   # (hkv, sel, d) fp32
        self._ws_v: Optional[torch.Tensor] = None
        self._ws_pos: Optional[torch.Tensor] = None  # (sel,)
        self._ws_age = 1 << 30
        # exact-mode incremental working set: blocks [0, _ws_blocks_upto)
        # are already dequantized into _ws_*; only newer blocks need I/O.
        self._ws_blocks_upto = 0
        self._ws_version = 0
        # decode prefix cache (sinks + cold working set) for _attend_union
        self._pfx_k: Optional[torch.Tensor] = None
        self._pfx_v: Optional[torch.Tensor] = None
        self._pfx_pos: Optional[torch.Tensor] = None
        self._pfx_key: Any = None
        # rolling arange buffer for hot-ring absolute positions
        self._pos_buf = torch.empty(0, device=device, dtype=torch.long)

        self.stats: dict[str, Any] = {
            "appended": 0,
            "blocks_spilled": 0,
            "refreshes": 0,
            "box_scan_blocks": 0,
            "block_read_bytes": 0,
            "last_selected_tokens": 0,
        }

    # -- ingestion ----------------------------------------------------------------------

    @property
    def offset(self) -> int:
        """Absolute position just past the last ingested token."""
        return self._hot_start + self._hot_len

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Ingest projected + RoPE'd ``k``/``v`` of shape ``(1, hkv, S, d)``.

        Sinks are diverted to L0; everything else enters the hot ring;
        overflow spills to L4 in complete ``B``-token blocks (so L4 always
        starts exactly at position ``n_sink`` and only complete blocks are
        persisted).
        """
        k = k[0].to(torch.float32)
        v = v[0].to(torch.float32)
        S = k.shape[1]
        if S == 0:
            return

        # 1) freeze the leading sinks (they never enter hot / L4)
        #    (ring empty + hot_start == n_sink <=> nothing but sinks ingested)
        if (
            self._n_sink < self.n_sink
            and self._hot_len == 0
            and self._hot_start == self._n_sink
            and self.sliding_window is None
        ):
            take = min(self.n_sink - self._n_sink, S)
            if take > 0:
                if self._sink_k is None:
                    self._sink_k = k[:, :take].clone()
                    self._sink_v = v[:, :take].clone()
                else:
                    self._sink_k = torch.cat([self._sink_k, k[:, :take]], dim=1)
                    self._sink_v = torch.cat([self._sink_v, v[:, :take]], dim=1)
                self._n_sink += take
                # the ring (and any future L4 blocks) start right after the
                # sinks: keep hot_start == n_sink so tier positions stay
                # disjoint by construction
                self._hot_start = self._n_sink
                k, v, S = k[:, take:], v[:, take:], S - take
                if S == 0:
                    return

        # 2) spill (or, for windowed layers, drop) complete blocks from the
        #    ring head while needed
        while self._hot_len + S > self._cap:
            spill = (self._hot_len // self.B) * self.B
            if self.sliding_window is not None:
                # windowed layers never read cold tokens: keep only the last
                # `sliding_window` old tokens alive; older ones are dead.
                keep_target = min(self._hot_len, self.sliding_window)
                drop = ((self._hot_len - keep_target) // self.B) * self.B
                if drop <= 0:
                    break
                keep = self._hot_len - drop
                # NOTE: slice to _hot_len, not to the preallocated capacity
                self._hot_k[:, :keep] = self._hot_k[:, drop : self._hot_len]
                self._hot_v[:, :keep] = self._hot_v[:, drop : self._hot_len]
                self._hot_len = keep
                self._hot_start += drop
                continue
            if spill == 0:
                break
            self._spill(
                self._hot_k[:, :spill].numpy(), self._hot_v[:, :spill].numpy()
            )
            keep = self._hot_len - spill
            # NOTE: slice to _hot_len, not to the preallocated capacity
            self._hot_k[:, :keep] = self._hot_k[:, spill : self._hot_len]
            self._hot_v[:, :keep] = self._hot_v[:, spill : self._hot_len]
            self._hot_len = keep
            self._hot_start += spill

        # 3) if a single huge chunk still does not fit, spill its leading
        #    blocks directly (keeping at least the ring capacity in the
        #    ring).  Windowed layers skip this: step 4 grows their ring so
        #    early-chunk queries never lose their window context.
        rem = self._hot_len + S - self._cap
        if rem > 0 and self.sliding_window is None:
            n_direct = min(
                ((rem + self.B - 1) // self.B) * self.B,
                (S // self.B) * self.B,
            )
            if n_direct > 0:
                self._spill(k[:, :n_direct].numpy(), v[:, :n_direct].numpy())
                # the spilled tokens never enter the ring; the survivors start
                # at hot_start + n_direct (keep tier positions disjoint!)
                self._hot_start += n_direct
                k, v, S = k[:, n_direct:], v[:, n_direct:], S - n_direct

        # 4) place into the ring; grow by < B only if truly unavoidable
        if self._hot_len + S > self._cap:
            grow = ((self._hot_len + S - self._cap + self.B - 1) // self.B) * self.B
            new_cap = self._cap + grow
            nk = torch.zeros(self.hkv, new_cap, self.d, device=self.device)
            nv = torch.zeros(self.hkv, new_cap, self.d, device=self.device)
            nk[:, : self._hot_len] = self._hot_k[:, : self._hot_len]
            nv[:, : self._hot_len] = self._hot_v[:, : self._hot_len]
            self._hot_k, self._hot_v, self._cap = nk, nv, new_cap

        self._hot_k[:, self._hot_len : self._hot_len + S] = k
        self._hot_v[:, self._hot_len : self._hot_len + S] = v
        self._hot_len += S
        self.stats["appended"] += S

    def _open_disk(self) -> None:
        if self._k_fd >= 0 or not self.disk:
            return
        xio.ensure_fd_limit()
        self._dir.mkdir(parents=True, exist_ok=True)
        O = os.O_CREAT | os.O_RDWR
        self._k_fd = xio.open_fd(self._dir / f"{self.name}.k8", O, 0o600, uncached=True)
        self._v_fd = xio.open_fd(self._dir / f"{self.name}.v8", O, 0o600, uncached=True)
        self._box_fd = xio.open_fd(self._dir / f"{self.name}.box", O, 0o600, uncached=True)

    @property
    def name(self) -> str:
        return f"hkv_stream_{self.key}"

    def _spill(self, k_np: np.ndarray, v_np: np.ndarray) -> None:
        """Persist complete B-token blocks ``(hkv, n*B, d)`` fp32 into L4."""
        n_blk = k_np.shape[1] // self.B
        if n_blk == 0:
            return
        used = n_blk * self.B
        k_np = np.ascontiguousarray(k_np[:, :used, :])
        v_np = np.ascontiguousarray(v_np[:, :used, :])
        kq, ks = boxmath.quantize_tokens_int8(k_np)   # (hkv, T, d) i8 / (hkv, T) f16
        vq, vs = boxmath.quantize_tokens_int8(v_np)
        hkv, B, d = self.hkv, self.B, self.d
        kq = kq.reshape(hkv, n_blk, B, d)
        ks = ks.reshape(hkv, n_blk, B)
        vq = vq.reshape(hkv, n_blk, B, d)
        vs = vs.reshape(hkv, n_blk, B)
        bmin, bmax, bscale = boxmath.compute_box_bounds(kq, ks)  # (hkv,n_blk,d)/(hkv,n_blk,)

        k_pay = np.concatenate(
            [kq, ks[..., None].astype(np.float16).view(np.int8)], axis=-1
        )  # (hkv, n_blk, B, d+2)
        v_pay = np.concatenate(
            [vq, vs[..., None].astype(np.float16).view(np.int8)], axis=-1
        )

        if self.disk:
            self._open_disk()
            kb = np.ascontiguousarray(k_pay.transpose(1, 0, 2, 3)).tobytes()
            vb = np.ascontiguousarray(v_pay.transpose(1, 0, 2, 3)).tobytes()
            box_rec = np.concatenate(
                [
                    bmin.astype(np.int8).transpose(1, 0, 2).ravel(),      # h-major per block
                    bmax.astype(np.int8).transpose(1, 0, 2).ravel(),
                    bscale.astype(np.float16).transpose(1, 0).ravel().view(np.int8),
                ]
            ).tobytes()
            # NOTE: transpose to (n_blk, ...) then ravel => block-major records
            xio.pwrite_all(self._k_fd, kb, self.n_blocks * self._blk_k_bytes)
            xio.pwrite_all(self._v_fd, vb, self.n_blocks * self._blk_v_bytes)
            xio.pwrite_all(self._box_fd, box_rec, self.n_blocks * self._blk_box_bytes)
        else:
            for i in range(n_blk):
                self._k_ram.append(np.ascontiguousarray(k_pay[:, i]))
                self._v_ram.append(np.ascontiguousarray(v_pay[:, i]))
                self._box_ram.append(self._pack_box(bmin[:, i], bmax[:, i], bscale[:, i]))
        self.n_blocks += n_blk
        self.stats["blocks_spilled"] += n_blk
        # Pruned mode must rescan on the next refresh (selection depends on
        # the query).  Exact mode extends its working set incrementally via
        # _ws_blocks_upto, so no wholesale invalidation is needed.
        if self.cfg.top_blocks_per_head is not None:
            self._ws_age = 1 << 30

    def _pack_box(self, bmin: np.ndarray, bmax: np.ndarray, bscale: np.ndarray) -> np.ndarray:
        """One block's box record: bmin | bmax | bscale (int8 bytes, h-major)."""
        return np.concatenate(
            [
                bmin.astype(np.int8).ravel(),
                bmax.astype(np.int8).ravel(),
                bscale.astype(np.float16).ravel().view(np.int8),
            ]
        )

    # -- block access --------------------------------------------------------------------

    def _block_pos(self, b: int) -> int:
        return self.n_sink + b * self.B

    def _read_blocks(self, blocks: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Gather payloads -> (hkv, n_sel*B, d+2) int8 for K and V."""
        if not blocks:
            z = np.zeros((self.hkv, 0, self.d + 2), dtype=np.int8)
            return z, z.copy()
        nb = len(blocks)
        if self.disk:
            kb = bytearray()
            vb = bytearray()
            ascending = all(blocks[i] < blocks[i + 1] for i in range(nb - 1))
            if ascending:
                # one positional read per contiguous run: exact mode collapses
                # to a single big read; scattered DC-Box hits still coalesce
                for start, count in coalesce_block_runs(blocks):
                    kb += xio.pread_single(
                        self._k_fd, count * self._blk_k_bytes, start * self._blk_k_bytes
                    )
                    vb += xio.pread_single(
                        self._v_fd, count * self._blk_v_bytes, start * self._blk_v_bytes
                    )
            else:
                for b in blocks:
                    kb += xio.pread_single(self._k_fd, self._blk_k_bytes, b * self._blk_k_bytes)
                    vb += xio.pread_single(self._v_fd, self._blk_v_bytes, b * self._blk_v_bytes)
            k = np.frombuffer(bytes(kb), dtype=np.int8).reshape(nb, self.hkv, self.B, self.d + 2)
            v = np.frombuffer(bytes(vb), dtype=np.int8).reshape(nb, self.hkv, self.B, self.d + 2)
            k = k.transpose(1, 0, 2, 3).reshape(self.hkv, nb * self.B, self.d + 2)
            v = v.transpose(1, 0, 2, 3).reshape(self.hkv, nb * self.B, self.d + 2)
        else:
            k = np.stack([self._k_ram[b] for b in blocks], axis=1).reshape(
                self.hkv, nb * self.B, self.d + 2
            )
            v = np.stack([self._v_ram[b] for b in blocks], axis=1).reshape(
                self.hkv, nb * self.B, self.d + 2
            )
        self.stats["block_read_bytes"] += nb * (self._blk_k_bytes + self._blk_v_bytes)
        return k, v

    def _box_chunk(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Box records for blocks ``[start, end)`` -> (bmin, bmax, bscale)."""
        n = end - start
        hd = self.hkv * self.d
        if self.disk:
            raw = xio.pread_single(
                self._box_fd, n * self._blk_box_bytes, start * self._blk_box_bytes
            )
            arr = np.frombuffer(raw, dtype=np.int8).reshape(n, self.hkv * (2 * self.d + 2))
        else:
            arr = np.stack(self._box_ram[start:end], axis=0)
        bmin = arr[:, :hd].reshape(n, self.hkv, self.d)
        bmax = arr[:, hd : 2 * hd].reshape(n, self.hkv, self.d)
        bscale = arr[:, 2 * hd :].copy().view(np.float16).reshape(n, self.hkv)
        self.stats["block_read_bytes"] += n * self._blk_box_bytes
        return bmin, bmax, bscale

    # -- DC-Box selection ------------------------------------------------------------------

    def _select_blocks(
        self, q_np: np.ndarray, exact: bool, token_budget: int
    ) -> list[int]:
        """Dual-channel box selection for one query tile.

        ``q_np``: ``(S, hq, d)`` float32 queries.  Per kv-head: best upper
        bound and best midpoint score over the tile's queries and heads;
        top-``k_u`` UB blocks union top-``k_m`` midpoint blocks per head;
        then ``[-lo..+hi]`` span expansion and a token budget cap.  ``exact``
        returns every block.
        """
        if self.n_blocks == 0:
            return []
        n = self.n_blocks
        if exact:
            return list(range(n))
        k_u = self.cfg.top_blocks_per_head or 0
        k_m = self.cfg.midpoint_blocks_per_head or 0
        if k_u <= 0 and k_m <= 0:
            return list(range(n))

        S = q_np.shape[0]
        group = max(1, self.hq // self.hkv)
        # GQA: kv-head h serves query heads [h*group, (h+1)*group) in
        # repeat_interleave order; a block matters to a kv-head when ANY of
        # its query heads scores high, so reduce with max over the group.
        q_pos_g = np.maximum(q_np, 0.0).reshape(S, self.hkv, group, self.d)
        q_neg_g = np.minimum(q_np, 0.0).reshape(S, self.hkv, group, self.d)
        q_g = q_np.reshape(S, self.hkv, group, self.d)
        c_d = (self.d + 4) * 2.0**-22
        q_norm = np.linalg.norm(q_g, axis=-1).max(axis=-1)  # (S, hkv)

        ub_best = np.full((n, self.hkv), -np.inf, dtype=np.float32)
        mid_best = np.full((n, self.hkv), -np.inf, dtype=np.float32)
        step = max(1, int(self.cfg.box_scan_chunk))
        for s0 in range(0, n, step):
            s1 = min(n, s0 + step)
            bmin, bmax, bscale = self._box_chunk(s0, s1)
            bm32 = bmin.astype(np.float32)
            bx32 = bmax.astype(np.float32)
            sc32 = bscale.astype(np.float32)  # (m, hkv)
            # UB: bscale_h * (q+ . bmax + q- . bmin) + higham margin
            ub = (
                np.einsum("shgd,mhd->smhg", q_pos_g, bx32)
                + np.einsum("shgd,mhd->smhg", q_neg_g, bm32)
            ).max(axis=3) * sc32[None, :, :]  # (S, m, hkv)
            box_norm = np.linalg.norm(np.maximum(np.abs(bm32), np.abs(bx32)), axis=-1)  # (m, hkv)
            ub = ub + c_d * q_norm[:, None, :] * (box_norm * sc32)[None, :, :]
            mid = (bm32 + bx32) * 0.5
            mid_s = np.einsum("shgd,mhd->smhg", q_g, mid).max(axis=3) * sc32[None, :, :]
            # best over the tile's queries (and per-head -> kv head below)
            np.maximum(ub_best[s0:s1], ub.max(axis=0), out=ub_best[s0:s1])
            np.maximum(mid_best[s0:s1], mid_s.max(axis=0), out=mid_best[s0:s1])
            self.stats["box_scan_blocks"] += s1 - s0

        chosen: set[int] = set()
        for h in range(self.hkv):
            if k_u > 0:
                kk = min(k_u, n)
                chosen.update(np.argpartition(ub_best[:, h], -kk)[-kk:].tolist())
            if k_m > 0:
                kk = min(k_m, n)
                chosen.update(np.argpartition(mid_best[:, h], -kk)[-kk:].tolist())

        if self.cfg.expand_hi > 0 or self.cfg.expand_lo < 0:
            expanded: set[int] = set()
            for b in chosen:
                lo = max(0, b + self.cfg.expand_lo)
                hi = min(n - 1, b + self.cfg.expand_hi)
                expanded.update(range(lo, hi + 1))
            chosen = expanded

        max_blocks = max(1, token_budget // self.B)
        if len(chosen) > max_blocks:
            rank = np.full(n, -np.inf, dtype=np.float32)
            for b in chosen:
                rank[b] = ub_best[b].max()
            chosen = set(np.argpartition(rank, -max_blocks)[-max_blocks:].tolist())
        return sorted(chosen)

    def _dequant(self, k_pay: np.ndarray, v_pay: np.ndarray, blocks: list[int]):
        """Payload -> fp32 K/V (hkv, sel, d) + int64 positions (sel,)."""
        T = k_pay.shape[1]
        # trailing 2 int8 bytes per token are one float16 scale -> (hkv, T)
        ks = k_pay[:, :, self.d :].copy().view(np.float16).astype(np.float32)[..., 0]
        vs = v_pay[:, :, self.d :].copy().view(np.float16).astype(np.float32)[..., 0]
        k = k_pay[:, :, : self.d].astype(np.float32) * ks[..., None]
        v = v_pay[:, :, : self.d].astype(np.float32) * vs[..., None]
        # positions vectorized (block-major payload order): pos = n_sink + b*B + i
        pos = (
            np.asarray(blocks, dtype=np.int64)[:, None] * self.B
            + np.arange(self.B, dtype=np.int64)[None, :]
            + self.n_sink
        ).reshape(T)
        return k, v, pos

    def _load_cold(self, q_np: np.ndarray, exact: bool, token_budget: int):
        """Select + dequant cold tokens for one tile -> (K, V, pos) torch or Nones."""
        if self.n_blocks == 0:
            return None, None, None
        blocks = self._select_blocks(q_np, exact, token_budget)
        if not blocks:
            return None, None, None
        k_pay, v_pay = self._read_blocks(blocks)
        k, v, pos = self._dequant(k_pay, v_pay, blocks)
        return (
            torch.from_numpy(k).to(self.device),
            torch.from_numpy(v).to(self.device),
            torch.from_numpy(pos).to(self.device),
        )

    def _refresh_exact_ws(self) -> None:
        """Extend the exact-mode working set with blocks spilled since the
        last refresh instead of re-reading the whole cold store.

        Blocks are immutable once spilled, so appending ``[ws_blocks_upto,
        n_blocks)`` yields the same tensor content as a full reload while
        doing O(new) I/O per step - on Windows this turns the per-refresh
        syscall storm into a handful of coalesced positional reads.
        """
        if self.n_blocks <= self._ws_blocks_upto:
            return
        new_blocks = list(range(self._ws_blocks_upto, self.n_blocks))
        k_pay, v_pay = self._read_blocks(new_blocks)
        k, v, pos = self._dequant(k_pay, v_pay, new_blocks)
        nk = torch.from_numpy(k).to(self.device)
        nv = torch.from_numpy(v).to(self.device)
        npos = torch.from_numpy(pos).to(self.device)
        if self._ws_k is None or self._ws_k.shape[1] == 0:
            self._ws_k, self._ws_v, self._ws_pos = nk, nv, npos
        else:
            self._ws_k = torch.cat([self._ws_k, nk], dim=1)
            self._ws_v = torch.cat([self._ws_v, nv], dim=1)
            self._ws_pos = torch.cat([self._ws_pos, npos], dim=0)
        self._ws_blocks_upto = self.n_blocks
        self._ws_version += 1
        self.stats["refreshes"] += 1
        self.stats["last_selected_tokens"] = int(self._ws_k.shape[1])

    def _hot_positions(self) -> torch.Tensor:
        """Rolling ``arange`` cache for hot-ring absolute positions.

        The ring start only moves on spills; the length grows by one token
        per decode step, so a cached buffer avoids a fresh ``arange``
        allocation on every single attention call.
        """
        end = self._hot_start + self._hot_len
        if self._pos_buf.shape[0] < end:
            self._pos_buf = torch.arange(end + 512, device=self.device, dtype=torch.long)
        return self._pos_buf[self._hot_start : end]

    # -- attention -------------------------------------------------------------------------

    def attend(
        self,
        q: torch.Tensor,            # (1, hq, S, d) fp32
        q_positions: torch.Tensor,   # (S,) int64 absolute
        *,
        scaling: float,
        exact: bool = False,
    ) -> torch.Tensor:
        """Tiered attention; returns ``(1, hq, S, d)`` fp32."""
        S = q.shape[2]
        group = self.hq // self.hkv

        # decode fast path: reuse the bounded working set between refreshes
        if S == 1:
            if exact:
                # exact mode: blocks are immutable, so the working set only
                # ever grows - extend it incrementally instead of re-reading
                # the whole cold store on every refresh.
                self._refresh_exact_ws()
                ws_k, ws_v, ws_pos = self._ws_k, self._ws_v, self._ws_pos
            elif self.n_blocks > 0 and self._ws_age >= self.cfg.refresh_interval:
                q_np = q[0].transpose(0, 1).numpy()  # (S=1, hq, d)
                budget = self.cfg.top_tokens
                ws_k, ws_v, ws_pos = self._load_cold(q_np, False, budget)
                self._ws_k, self._ws_v, self._ws_pos = ws_k, ws_v, ws_pos
                self._ws_age = 0
                self._ws_version += 1
                self.stats["refreshes"] += 1
                self.stats["last_selected_tokens"] = 0 if ws_k is None else int(ws_k.shape[1])
            else:
                ws_k, ws_v, ws_pos = self._ws_k, self._ws_v, self._ws_pos
            out = self._attend_union(q, q_positions, ws_k, ws_v, ws_pos, scaling=scaling)
            self._ws_age += 1
            return out
        ws_k = ws_v = ws_pos = None

        # prefill: tile the queries, select candidates per tile
        tile = max(1, self.cfg.prefill_tile)
        q_t = q[0]  # (hq, S, d) fp32
        outs = []
        budget = 1 << 30 if exact else self.cfg.prefill_top_tokens
        for t0 in range(0, S, tile):
            t1 = min(S, t0 + tile)
            qt = q_t[:, t0:t1, :]                       # (hq, s, d)
            qpos = q_positions[t0:t1]
            if self.n_blocks > 0:
                if exact:
                    # shared immutable working set: read each new block once
                    # for the whole prefill instead of once per tile
                    self._refresh_exact_ws()
                    ws_k, ws_v, ws_pos = self._ws_k, self._ws_v, self._ws_pos
                else:
                    q_np = qt.transpose(0, 1).numpy()   # (s, hq, d)
                    ws_k, ws_v, ws_pos = self._load_cold(q_np, False, budget)
            else:
                ws_k = ws_v = ws_pos = None
            outs.append(
                self._attend_union(
                    qt.unsqueeze(0),  # (1, hq, s, d)
                    qpos,
                    ws_k,
                    ws_v,
                    ws_pos,
                    scaling=scaling,
                )
            )
        return torch.cat(outs, dim=2)

    def _attend_union(
        self,
        q: torch.Tensor,            # (1, hq, S, d) fp32
        q_positions: torch.Tensor,   # (S,)
        ws_k, ws_v, ws_pos,          # cold selections or None
        *,
        scaling: float,
    ) -> torch.Tensor:
        hq, S = q.shape[1], q.shape[2]
        K: torch.Tensor
        V: torch.Tensor
        P: torch.Tensor

        if S == 1:
            # decode: sinks + the persistent cold working set are stable
            # between refreshes, so cache their concatenation and pay only a
            # single [prefix | hot] cat per token.
            pfx_key = (self._n_sink, self._ws_version)
            if self._pfx_key != pfx_key:
                k_parts: list[torch.Tensor] = []
                v_parts: list[torch.Tensor] = []
                p_parts: list[torch.Tensor] = []
                if self._n_sink > 0:
                    k_parts.append(self._sink_k[:, : self._n_sink])
                    v_parts.append(self._sink_v[:, : self._n_sink])
                    p_parts.append(torch.arange(self._n_sink, device=self.device))
                if ws_k is not None and ws_k.shape[1] > 0:
                    k_parts.append(ws_k)
                    v_parts.append(ws_v)
                    p_parts.append(ws_pos)
                if k_parts:
                    self._pfx_k = torch.cat(k_parts, dim=1)
                    self._pfx_v = torch.cat(v_parts, dim=1)
                    self._pfx_pos = torch.cat(p_parts, dim=0)
                else:
                    self._pfx_k = self._pfx_v = self._pfx_pos = None
                self._pfx_key = pfx_key

            if self._hot_len > 0:
                hot_k = self._hot_k[:, : self._hot_len]
                hot_v = self._hot_v[:, : self._hot_len]
                hot_pos = self._hot_positions()
                if self._pfx_k is not None:
                    K = torch.cat([self._pfx_k, hot_k], dim=1)   # (hkv, T, d)
                    V = torch.cat([self._pfx_v, hot_v], dim=1)
                    P = torch.cat([self._pfx_pos, hot_pos], dim=0)  # (T,)
                else:
                    K, V, P = hot_k, hot_v, hot_pos
            elif self._pfx_k is not None:
                K, V, P = self._pfx_k, self._pfx_v, self._pfx_pos
            else:
                return torch.zeros_like(q)
        else:
            # prefill: per-tile cold selections differ, build the full union
            # (sinks + cold + hot) fresh for every tile.
            k_parts = []
            v_parts = []
            p_parts = []
            if self._n_sink > 0:
                k_parts.append(self._sink_k[:, : self._n_sink])
                v_parts.append(self._sink_v[:, : self._n_sink])
                p_parts.append(torch.arange(self._n_sink, device=self.device))
            if ws_k is not None and ws_k.shape[1] > 0:
                k_parts.append(ws_k)
                v_parts.append(ws_v)
                p_parts.append(ws_pos)
            if self._hot_len > 0:
                k_parts.append(self._hot_k[:, : self._hot_len])
                v_parts.append(self._hot_v[:, : self._hot_len])
                p_parts.append(self._hot_positions())
            if not k_parts:
                return torch.zeros_like(q)
            K = torch.cat(k_parts, dim=1)   # (hkv, T, d)
            V = torch.cat(v_parts, dim=1)
            P = torch.cat(p_parts, dim=0)  # (T,)

        group = hq // self.hkv
        qg = q[0].reshape(self.hkv, group, S, self.d)          # no copy
        scores = torch.einsum("hgsd,htd->hgst", qg, K) * scaling  # (hkv, g, S, T)
        causal = P[None, None, None, :] > q_positions[None, None, :, None]
        if self.sliding_window is not None:
            # windowed layers: mask tokens outside [q - W + 1, q]
            stale = P[None, None, None, :] <= (
                q_positions[None, None, :, None] - self.sliding_window
            )
            causal = causal | stale
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.einsum("hgst,htd->hgsd", probs, V)          # (hkv, g, S, d)
        return out.reshape(1, hq, S, self.d)

    # -- telemetry -------------------------------------------------------------------------

    def kv_bytes(self) -> dict[str, int]:
        sink_b = self._n_sink * self.hkv * self.d * 4 * 2
        hot_b = self._hot_len * self.hkv * self.d * 4 * 2
        l4_b = self.n_blocks * (self._blk_k_bytes + self._blk_v_bytes + self._blk_box_bytes)
        if self.disk:
            return {"sink": sink_b, "hot": hot_b, "l4_ram": 0, "l4_disk": l4_b}
        return {"sink": sink_b, "hot": hot_b, "l4_ram": l4_b, "l4_disk": 0}

    def close(self) -> None:
        for fd in (self._k_fd, self._v_fd, self._box_fd):
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
        self._k_fd = self._v_fd = self._box_fd = -1
        # release big fp32 buffers promptly (exact-mode working sets can be
        # multi-GiB after long contexts)
        self._ws_k = self._ws_v = self._ws_pos = None
        self._pfx_k = self._pfx_v = self._pfx_pos = None


# --------------------------------------------------------------------------------------
# HF Cache facade + runtime
# --------------------------------------------------------------------------------------


class HorizonTorchGQACache(_HFCache):
    """A ``transformers`` ``Cache`` facade over the tiered streams.

    The wrapped attention modules do their own tiered storage and never call
    ``update``; this class only tracks token accounting (via
    ``cache_position``) so ``model.forward`` computes correct
    positions/masks, and satisfies the ``Cache`` protocol checks inside
    ``generate``.  Batch size 1 only.
    """

    def __init__(self, runtime: "HorizonGQARuntime"):
        # transformers>=4.57 requires `layers` / `layer_class_to_replicate`;
        # older versions accept a plain no-arg init.  Satisfy both.
        try:
            super().__init__(layers=[])
        except TypeError:
            try:
                super().__init__()
            except Exception:
                pass
        self.runtime = runtime
        self._total = 0

    # -- Cache protocol -------------------------------------------------------------------

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, *args, **kwargs):
        # storage happens inside the wrapped attention; pass through untouched
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._total

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def is_compileable(self) -> bool:
        return False

    # unsupported batch helpers -----------------------------------------------------
    def batch_repeat_interleave(self, *a, **k):  # pragma: no cover
        raise NotImplementedError("HorizonKV torch GQA backend is batch size 1")

    def batch_split(self, *a, **k):  # pragma: no cover
        raise NotImplementedError("HorizonKV torch GQA backend is batch size 1")

    def batch_select_indices(self, *a, **k):  # pragma: no cover
        raise NotImplementedError("HorizonKV torch GQA backend is batch size 1")

    def reorder_cache(self, *a, **k):  # pragma: no cover
        raise NotImplementedError("beam search is not supported by the HorizonKV torch GQA backend")

    def crop(self, max_length: int) -> None:  # pragma: no cover
        """No-op: tier storage is owned by the streams, not this facade.

        ``generate`` crops caches only in beam / assisted paths, which this
        batch-1 backend does not support; cropping silently would desync the
        tiered state, so we keep storage intact on purpose.
        """
        return None

    def __repr__(self) -> str:  # pragma: no cover
        return f"HorizonTorchGQACache(total={self._total}, streams={len(self.runtime.streams)})"

    # -- accounting -----------------------------------------------------------------------

    def note_forward(self, cache_position: Optional[torch.Tensor]) -> None:
        if cache_position is not None and len(cache_position) > 0:
            self._total = max(self._total, int(cache_position[-1]) + 1)


class HorizonGQARuntime:
    """Attachment handle: holds per-stream state + the HF cache facade."""

    def __init__(
        self,
        model,
        *,
        cfg: HorizonGQAConfig,
        nvme_dir: Optional[Path],
        device: torch.device,
    ):
        self.model_ref = weakref.ref(model)
        self.cfg = cfg
        self.nvme_dir = Path(nvme_dir) if nvme_dir else None
        if self.nvme_dir:
            self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.streams: dict[int, TorchGQAStream] = {}
        self.wrapped: list[Any] = []
        self._detached = False
        self.cache = HorizonTorchGQACache(self)
        # looped-model bookkeeping (set by attach_hf_gqa): one KV stream per
        # (loop, physical layer) - Nanbeige4.3-3B: 22 layers x 2 loops = 44.
        self.num_loops = 1
        self.num_cache_layers = 0

    # -- stream management ------------------------------------------------------------------

    def stream_for(self, key: int, module) -> TorchGQAStream:
        st = self.streams.get(key)
        if st is None:
            sliding = getattr(module, "sliding_window", None)
            if sliding:
                sliding = int(sliding)
            hq, hkv, d = _gqa_dims(module)
            st = TorchGQAStream(
                key,
                hkv,
                hq,
                d,
                cfg=self.cfg,
                device=self.device,
                nvme_dir=self.nvme_dir,
                sliding_window=sliding,
            )
            self.streams[key] = st
        return st

    # -- telemetry ---------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        agg: dict[str, Any] = {
            "streams": len(self.streams),
            "total_tokens": self.cache._total,
        }
        tot = {"sink": 0, "hot": 0, "l4_ram": 0, "l4_disk": 0}
        per: dict[int, dict[str, int]] = {}
        for key, st in self.streams.items():
            b = st.kv_bytes()
            per[key] = b
            for k in tot:
                tot[k] += b[k]
        agg["kv_bytes"] = tot
        agg["kv_mib"] = {k: round(v / 1024 / 1024, 3) for k, v in tot.items()}
        agg["per_stream"] = per
        agg["blocks"] = sum(st.n_blocks for st in self.streams.values())
        agg["refreshes"] = sum(st.stats["refreshes"] for st in self.streams.values())
        return agg

    def close(self) -> None:
        for st in self.streams.values():
            st.close()
        self.streams.clear()



# --------------------------------------------------------------------------------------
# Attention module wrapping
# --------------------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    """Apply rotate-half RoPE to (bs, h, S, d) tensors.

    ``cos``/``sin`` may arrive as (bs, S, d) (HF convention) or already
    broadcast-ready (bs, 1, S, d)."""
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


def is_gqa_attention_module(mod: Any) -> bool:
    """Heuristic detector for Llama/Nanbeige/Qwen-style GQA attention modules."""
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if not hasattr(mod, attr):
            return False
    return hasattr(mod, "rotary_emb") or getattr(mod, "layer_idx", None) is not None


def _gqa_dims(module: Any) -> tuple[int, int, int]:
    """Derive ``(num_heads, num_kv_heads, head_dim)`` across transformers versions.

    transformers>=4.55 dropped ``num_heads`` / ``num_key_value_heads`` from
    attention modules (heads are inferred from projections), so fall back
    to ``q_proj``/``k_proj`` output widths and ``num_key_value_groups``.
    """
    d = int(getattr(module, "head_dim", 0) or 0)
    if d <= 0:
        raise ValueError("attention module must expose head_dim")
    hq = int(getattr(module, "num_heads", 0) or 0)
    if hq <= 0:
        hq = int(module.q_proj.out_features) // d
    hkv = int(getattr(module, "num_key_value_heads", 0) or 0)
    if hkv <= 0:
        groups = int(getattr(module, "num_key_value_groups", 0) or 0)
        if groups > 0 and hq % groups == 0:
            hkv = hq // groups
        else:
            hkv = int(module.k_proj.out_features) // d
    if hq % hkv != 0:
        raise ValueError(f"invalid GQA geometry: hq={hq}, hkv={hkv}")
    return hq, hkv, d


def _wrapped_attention_forward(runtime: HorizonGQARuntime, module: Any):
    """Build a replacement ``forward`` for one frozen GQA attention module."""

    def forward(
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Any] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Any,
    ):
        # transformers>=4.58 renames past_key_value -> past_key_values
        past_key_value = kwargs.pop("past_key_values", past_key_value)
        if output_attentions:
            raise NotImplementedError("HorizonKV wrapped attention does not return weights")
        if hidden_states.shape[0] != 1:
            raise NotImplementedError("HorizonKV torch GQA backend is batch size 1")
        bsz, S, _ = hidden_states.shape
        hq, hkv, head_dim = _gqa_dims(module)
        if position_ids is None:
            if cache_position is None:
                raise ValueError("HorizonKV requires position_ids or cache_position")
            position_ids = cache_position.unsqueeze(0)

        stream_key = kwargs.get("cache_layer_idx", None)
        if stream_key is None:
            layer_idx = getattr(module, "layer_idx", None) or 0
            if runtime.num_loops > 1 and runtime.num_cache_layers:
                # Looped transformers (Nanbeige4.3) keep one KV stream per
                # (loop, physical layer).  When the host model omits the
                # explicit cache_layer_idx kwarg, fall back to the module's
                # call counter: every physical layer fires once per loop,
                # in loop order, on every forward pass.
                seq = int(getattr(module, "_hkv_call_seq", 0))
                module._hkv_call_seq = seq + 1
                n_phys = max(1, runtime.num_cache_layers // runtime.num_loops)
                stream_key = (seq % runtime.num_loops) * n_phys + layer_idx
            else:
                stream_key = layer_idx
        stream = runtime.stream_for(int(stream_key), module)

        # --- projections (frozen module weights) ---
        q = module.q_proj(hidden_states)
        k = module.k_proj(hidden_states)
        v = module.v_proj(hidden_states)
        dtype = q.dtype
        q = q.view(bsz, S, hq, head_dim).transpose(1, 2)
        k = k.view(bsz, S, hkv, head_dim).transpose(1, 2)
        v = v.view(bsz, S, hkv, head_dim).transpose(1, 2)

        # --- optional per-head QK norm (Qwen3-style, pre-RoPE) ---
        q_norm = getattr(module, "q_norm", None)
        k_norm = getattr(module, "k_norm", None)
        if q_norm is not None and hasattr(q_norm, "weight") and q_norm.weight.shape[-1] == head_dim:
            q = q_norm(q).to(q.dtype)
        if k_norm is not None and hasattr(k_norm, "weight") and k_norm.weight.shape[-1] == head_dim:
            k = k_norm(k).to(k.dtype)

        # --- RoPE: prefer the precomputed position_embeddings the model
        #     passes down (transformers>=4.55); fall back to the module's own
        #     rotary table (Nanbeige / older transformers) ---
        pos_ids = position_ids
        if pos_ids.dim() > 1:
            pos_ids = pos_ids[0]
        cos_sin = kwargs.get("position_embeddings", None)
        if cos_sin is None:
            rotary = getattr(module, "rotary_emb", None)
            if rotary is None:
                raise ValueError(
                    "HorizonKV requires position_embeddings (or module.rotary_emb)"
                )
            # HF & Nanbeige rotary tables expect (batch, seq) position ids
            pos_2d = position_ids if position_ids.dim() == 2 else position_ids.unsqueeze(0)
            cos, sin = rotary(v, pos_2d)
        else:
            cos, sin = cos_sin
        q, k = _apply_rope(q, k, cos.to(q.dtype), sin.to(q.dtype))

        # --- tiered store + attention ---
        stream.append(k, v)
        runtime.cache.note_forward(cache_position)
        scaling = float(getattr(module, "scaling", head_dim**-0.5))
        exact = runtime.cfg.top_blocks_per_head is None
        out = stream.attend(
            q.to(torch.float32),
            pos_ids.to(runtime.device),
            scaling=scaling,
            exact=exact,
        )
        attn_output = out.to(dtype).transpose(1, 2).reshape(bsz, S, hq * head_dim)
        attn_output = module.o_proj(attn_output)
        # mirror the original forward's return arity (2 on transformers>=4.55,
        # 3 on older HF + Nanbeige-style custom code)
        if getattr(module, "_hkv_ret_arity", 3) == 2:
            return attn_output, None
        return attn_output, None, past_key_value

    return forward


def _has_softcapping(module: Any) -> bool:
    return getattr(module, "attn_logit_softcapping", None) not in (None, 1.0)


def _forward_return_arity(fn: Any) -> int:
    """Number of values the original attention ``forward`` returns (2 or 3).

    HF decoder layers unpack whatever their attention returns:
    transformers<=4.54 / Nanbeige custom code return
    ``(attn_output, attn_weights, present_key_value)`` (3 values), while
    transformers>=4.55 attention returns ``(attn_output, attn_weights)`` (2).
    The wrapped forward must mirror the original's arity exactly or every
    caller's unpack breaks.  Parsed via AST on the (unwrapped) source;
    defaults to 3 (the classic HF + custom-remote-code convention).
    """
    import ast
    import inspect
    import textwrap

    try:
        fn = inspect.unwrap(fn)
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except Exception:
        return 3
    arity = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
            n = len(node.value.elts)
            if n in (2, 3):
                arity = max(arity, n)
    return arity if arity in (2, 3) else 3


def attach_hf_gqa(
    model,
    *,
    nvme_dir: Optional[os.PathLike | str] = None,
    cfg: Optional[HorizonGQAConfig] = None,
    device: Optional[torch.device] = None,
) -> HorizonGQARuntime:
    """Attach HorizonKV to a frozen HF GQA model (Llama/Qwen/Mistral/Nanbeige).

    Wraps every GQA attention module's ``forward`` (projections, optional
    QK-norm and RoPE are delegated to the frozen module), installs the
    tiered per-stream caches, and returns a runtime.  Use
    ``runtime.cache`` as ``past_key_values`` with ``use_cache=True``, or
    simply call :func:`generate_hkv`.
    """
    cfg = cfg or HorizonGQAConfig()
    device = device or next(model.parameters()).device
    if device.type == "cpu":
        # thread + denormal tuning for pure-CPU inference (Windows laptops)
        configure_cpu_threads()
    runtime = HorizonGQARuntime(model, cfg=cfg, nvme_dir=Path(nvme_dir) if nvme_dir else None, device=device)

    for name, mod in model.named_modules():
        if not is_gqa_attention_module(mod):
            continue
        if _has_softcapping(mod):
            # Gemma2-style softcap layers are skipped, mirroring upstream
            # HorizonKV attach() behaviour; they keep stock attention.
            continue
        if getattr(mod, "_hkv_orig_forward", None) is not None:
            continue  # already attached
        mod._hkv_orig_forward = mod.forward
        mod._hkv_ret_arity = _forward_return_arity(mod.forward)
        # NOTE: a *plain function* attribute, NOT types.MethodType - binding the
        # module would collide with the `hidden_states` parameter on every
        # keyword-style caller (all modern HF decoder layers call attention
        # with hidden_states=... as a keyword).
        mod.forward = _wrapped_attention_forward(runtime, mod)
        runtime.wrapped.append(mod)
    if not runtime.wrapped:
        detach_hf_gqa(model)
        raise ValueError(
            "attach_hf_gqa: no GQA attention modules found "
            "(expected q/k/v/o_proj + rotary_emb); is this an MLA or sliding-window model?"
        )
    # Looped-model stream keying (Nanbeige4.3: 22 physical layers x 2 loops
    # = 44 effective KV streams).  The model's own forward passes
    # ``cache_layer_idx = loop_idx * n_layers + layer_idx`` whenever
    # ``use_cache=True``; the call-counter fallback in the wrapper only
    # fires if a host model forgets that kwarg.
    mcfg = getattr(model, "config", None)
    num_loops = 1
    if mcfg is not None:
        lw = getattr(mcfg, "loop_loss_weights", None)
        num_loops = (len(lw) + 1) if lw else int(getattr(mcfg, "num_loops", 1) or 1)
    runtime.num_loops = max(1, int(num_loops))
    runtime.num_cache_layers = len(runtime.wrapped) * runtime.num_loops
    return runtime


def detach_hf_gqa(model) -> None:
    """Restore all wrapped attention modules to their original forwards."""
    for _, mod in model.named_modules():
        orig = getattr(mod, "_hkv_orig_forward", None)
        if orig is not None:
            mod.forward = orig
            del mod._hkv_orig_forward
        for junk in ("_hkv_ret_arity", "_hkv_call_seq"):
            if hasattr(mod, junk):
                delattr(mod, junk)


# --------------------------------------------------------------------------------------
# Chunked generation
# --------------------------------------------------------------------------------------


@torch.inference_mode()
def generate_hkv(
    model,
    tokenizer,
    prompt: Optional[str] = None,
    *,
    input_ids: Optional[torch.Tensor] = None,
    runtime: Optional[HorizonGQARuntime] = None,
    max_new_tokens: int = 256,
    prefill_chunk: int = 256,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    do_sample: Optional[bool] = None,
    eos_token_id: Optional[int] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Chunked-prefill + sampling generation with the tiered KV cache.

    Prefill is fed through the model in ``prefill_chunk``-token slices so
    peak activation memory stays bounded; decode proceeds one token at a
    time.  Returns ``{"text": str, "token_ids": list, "runtime": runtime}``.
    """
    if do_sample is None:
        do_sample = temperature is not None and temperature > 0.0
    if input_ids is None:
        if prompt is None:
            raise ValueError("provide prompt or input_ids")
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    input_ids = input_ids.to(next(model.parameters()).device)
    if runtime is None:
        # attach with defaults if the caller manages a runtime manually
        runtime = attach_hf_gqa(model)
    cache = runtime.cache
    device = next(model.parameters()).device

    # --- chunked prefill ---
    n = input_ids.shape[1]
    t0 = time.time()
    logits = None
    for s0 in range(0, n, prefill_chunk):
        chunk = input_ids[:, s0 : s0 + prefill_chunk]
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
        logits = out.logits
    prefill_s = time.time() - t0
    if verbose:
        print(f"[hkv] prefill {n} tok in {prefill_s:.2f}s", file=sys.stderr)

    # --- decode ---
    if do_sample:
        temperature = float(temperature if temperature > 0 else 1e-5)

    eos = eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    gen_ids: list[int] = []
    cur = logits[:, -1, :]
    t0 = time.time()
    for step in range(max_new_tokens):
        if do_sample:
            probs = torch.softmax(cur.float() / temperature, dim=-1)
            if top_k and top_k > 0:
                kth = min(top_k, probs.shape[-1])
                kvals, _ = torch.topk(probs, kth, dim=-1)
                mask = probs < kvals[:, -1:]
                probs = probs.masked_fill(mask, 0.0)
            if top_p is not None and top_p < 1.0:
                sp, si = torch.sort(probs, descending=True, dim=-1)
                cum = torch.cumsum(sp, dim=-1)
                keep = cum - sp <= top_p
                keep[:, 0] = True
                sp = sp * keep
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                idx = torch.multinomial(sp, 1)
                nxt = si.gather(-1, idx)
            else:
                nxt = torch.multinomial(probs, 1)
        else:
            nxt = cur.argmax(dim=-1, keepdim=True)
        tok = int(nxt.item())
        gen_ids.append(tok)
        if eos is not None and tok == eos:
            break
        if step == max_new_tokens - 1:
            break
        out = model(input_ids=nxt.to(device), past_key_values=cache, use_cache=True)
        cur = out.logits[:, -1, :]
    decode_s = time.time() - t0
    if verbose:
        print(f"[hkv] decode {len(gen_ids)} tok in {decode_s:.2f}s", file=sys.stderr)

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {
        "text": text,
        "token_ids": gen_ids,
        "runtime": runtime,
        "timing": {"prefill_s": prefill_s, "decode_s": decode_s, "prompt_tokens": n},
    }
