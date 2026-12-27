"""Shared sound int8 quantization and DC-Box bounding-box math.

Adapted from the audited implementations in :mod:`horizonkv.torch_mla`
(``_fp16_scale_ceil`` / ``_compute_box_bounds``, v0.2.1 outward-rounding and
IEEE-754 fix-up semantics) and generalized to arbitrary leading batch
dimensions so GQA blocks can be keyed per ``(block, kv_head)``:

* :func:`fp16_scale_ceil` - smallest float16 scale ``s > 0`` such that
  ``127 * float64(s) >= amax`` AND ``127 * float32(s) >= amax`` (bit-exact,
  walks ``np.nextafter`` until satisfied).
* :func:`compute_box_bounds` - exact outward ``[floor(min/s), ceil(max/s)]``
  int8 bounding boxes with float64/float32 outward fix-ups so that

      bmin * bscale <= min_t(x_i8 * s_f16) <= max_t(x_i8 * s_f16) <= bmax * bscale

  holds with ZERO underestimation and zero clipping even on adversarial
  ``127/128`` inputs.  Includes the 1-ULP bscale bump fallback when the
  fix-up would overflow the int8 range.
* :func:`higham_margin` - Higham's Cauchy-Schwarz float32 GEMM rounding bound
  ``c_D * ||q||_2 * ||max(|bmin|,|bmax|)||_2 * bscale`` with
  ``c_D = (D + 4) * 2^-22``.

All functions operate on numpy arrays with any number of leading batch
dimensions; callers reshape to ``(..., B, D)`` / ``(..., B)`` as needed.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "FP16_MIN_POS",
    "fp16_scale_ceil",
    "compute_box_bounds",
    "higham_margin",
    "quantize_tokens_int8",
]

# Smallest positive float16 (2^-24): exact as float32 normal, so sub-token
# amax values never produce 0 / NaN scales.
FP16_MIN_POS = np.nextafter(np.float16(0.0), np.float16(1.0))
_FP16_MIN_POS_F = float(FP16_MIN_POS)
_FP16_MAX_F = float(np.finfo(np.float16).max)


def fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Smallest float16 scale ``s > 0`` so ``127 * f64(s) >= amax`` and ``127 * f32(s) >= amax``.

    Bit-exact at the IEEE-754 level: candidate scales are walked with
    ``np.nextafter`` (up to 4 bumps) until BOTH the float64 and float32
    products dominate ``amax``.
    """
    amax64 = np.maximum(np.asarray(amax, dtype=np.float64), 0.0)
    amax32 = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(0.0))
    max_f16 = np.float16(np.finfo(np.float16).max)
    raw = np.clip(amax64 / 127.0, _FP16_MIN_POS_F, _FP16_MAX_F).astype(np.float16)
    raw = np.maximum(raw, FP16_MIN_POS)
    for _ in range(4):
        under = (
            ((raw.astype(np.float64) * 127.0) < amax64)
            | ((raw.astype(np.float32) * np.float32(127.0)) < amax32)
        ) & (raw < max_f16)
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def compute_box_bounds(
    x_i8: np.ndarray,   # (..., B, D) int8 quantized tokens
    s_f16: np.ndarray,  # (..., B) float16 per-token dequant scales
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact outward ``[floor(min/s), ceil(max/s)]`` int8 bounding boxes.

    Returns ``(bmin_i, bmax_i, bscale)`` where ``bmin_i``/``bmax_i`` are int8
    bounds (``(..., D)`` int8-safe integers as float32) and ``bscale`` is the
    outward-rounded float16 box scale (``(...)``).  The invariant
    ``bmin_i * bscale <= min_t(x_i8 * s_f16) <= max_t(...) <= bmax_i * bscale``
    holds in BOTH float64 and float32.
    """
    x64 = x_i8.astype(np.float64) * s_f16.astype(np.float64)[..., None]
    xmin = x64.min(axis=-2)          # (..., D)
    xmax = x64.max(axis=-2)          # (..., D)
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=-1)  # (...)
    bscale = fp16_scale_ceil(amax)   # (...)

    def _bounds_for(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s64 = scale.astype(np.float64)[..., None]
        s32 = scale.astype(np.float32)[..., None]
        bmin_i = np.floor(xmin / s64)
        bmax_i = np.ceil(xmax / s64)
        bad_min = (bmin_i * s64 > xmin) | (bmin_i.astype(np.float32) * s32 > xmin.astype(np.float32))
        if np.any(bad_min):
            bmin_i = np.where(bad_min, bmin_i - 1.0, bmin_i)
        bad_max = (bmax_i * s64 < xmax) | (bmax_i.astype(np.float32) * s32 < xmax.astype(np.float32))
        if np.any(bad_max):
            bmax_i = np.where(bad_max, bmax_i + 1.0, bmax_i)
        return bmin_i, bmax_i

    bmin_i, bmax_i = _bounds_for(bscale)
    # If outward fix-up exceeded [-127, 127], bump bscale by 1 ULP and recompute.
    need_bump = np.any((bmin_i < -127.0) | (bmax_i > 127.0), axis=-1)
    if np.any(need_bump):
        max_f16 = np.float16(np.finfo(np.float16).max)
        bscale = np.where(
            need_bump & (bscale < max_f16),
            np.nextafter(bscale, np.float16(np.inf)),
            bscale,
        )
        bmin_i, bmax_i = _bounds_for(bscale)
    return bmin_i, bmax_i, bscale


def higham_margin(
    q: np.ndarray,          # (..., S, D) float32 queries
    bmin_i: np.ndarray,     # (..., D) int8 box mins
    bmax_i: np.ndarray,     # (..., D) int8 box maxs
    bscale: np.ndarray,     # (...) float16 box scales
) -> np.ndarray:
    """Higham Cauchy-Schwarz float32 rounding margin for one query-vs-box GEMM.

    ``c_D * ||q||_2 * ||max(|bmin|,|bmax|)||_2 * bscale`` with
    ``c_D = (D + 4) * 2^-22`` (per GEMM dimensionality broadcastable by
    callers).  Shapes are broadcast by the caller; this helper expects
    ``q`` with the query dimension second-to-last.
    """
    d = q.shape[-1]
    c_d = (d + 4) * 2.0**-22
    q_norm = np.linalg.norm(q.astype(np.float64), axis=-1)          # (..., S)
    box_norm = np.linalg.norm(
        np.maximum(np.abs(bmin_i.astype(np.float64)), np.abs(bmax_i.astype(np.float64))),
        axis=-1,
    ) * bscale.astype(np.float64)                                    # (...)
    return c_d * q_norm * box_norm


def quantize_tokens_int8(
    k: np.ndarray,  # (..., T, D) float32 (RoPE'd) keys
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric int8 quantization with subnormal-safe float16 scales.

    Returns ``(q_i8 (..., T, D) int8, scale (..., T) float16)``.  Scales are
    clipped to ``[2^-24, 65504]`` so all-zero / tiny tokens never yield 0 or
    NaN scales (v0.2.1 P0-8 fix), and ``127.0 * scale >= amax`` is enforced
    bit-exactly with a ``nextafter`` walk.
    """
    k32 = k.astype(np.float32)
    amax = np.abs(k32).max(axis=-1)  # (..., T)
    if np.any(amax > 127.0 * _FP16_MAX_F):
        raise ValueError(
            "Key magnitude exceeds the int8+fp16-scale envelope "
            f"(amax > {127.0 * _FP16_MAX_F:.3g}); refusing to unsoundly clip."
        )
    scale = fp16_scale_ceil(amax)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(scale > 0, 1.0 / scale.astype(np.float32), 0.0)
        q = np.rint(k32 * inv[..., None])
    q = np.clip(q, -127.0, 127.0).astype(np.int8)
    # exactness of `scale` walk already guarantees 127*s >= amax, so clipping
    # at 127 never loses information (|k| <= 127*s by construction).
    assert not np.any(scale.astype(np.float32) == 0)
    assert np.all(np.isfinite(scale.astype(np.float32)))
    return q, scale
