"""CPU speed benchmark for the HorizonKV torch GQA backend.

Simulates the exact KV geometry of Nanbeige4.3-3B (44 streams = 22 physical
layers x 2 loops, 8 KV heads, 128-dim) so you can tune knobs on your laptop
before downloading the weights:

    python scripts/bench_torch_gqa.py                     # hot-ring only
    python scripts/bench_torch_gqa.py --context 8192 16384 --hot-window 2048
    python scripts/bench_torch_gqa.py --exact             # exact mode
    python scripts/bench_torch_gqa.py --nvme-dir D:/hkv   # disk L4

Reports prefill tok/s, steady-state decode tok/s, and per-tier memory.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from horizonkv.torch_gqa import HorizonGQAConfig, TorchGQAStream, configure_cpu_threads

# Nanbeige4.3-3B KV geometry (per stream)
HKV, HQV, D = 8, 48, 128
N_STREAMS = 44  # 22 physical layers x 2 loops


def bench_one(context: int, hot_window: int, args, nvme_dir) -> dict:
    cfg = HorizonGQAConfig(
        n_sink=args.sinks,
        hot_window=hot_window,
        block_size=args.block_size,
        top_blocks_per_head=None if args.exact else args.top_blocks,
        midpoint_blocks_per_head=args.midpoint_blocks,
        top_tokens=args.top_tokens,
        refresh_interval=args.refresh_interval,
    )
    streams = [
        TorchGQAStream(
            i, HKV, HQV, D, cfg=cfg, device=torch.device("cpu"), nvme_dir=nvme_dir
        )
        for i in range(args.streams)
    ]
    scale = D ** -0.5

    # --- prefill ---
    torch.manual_seed(0)
    remaining = context
    t0 = time.perf_counter()
    while remaining > 0:
        chunk = min(args.prefill_chunk, remaining)
        k = torch.randn(1, HKV, chunk, D)
        v = torch.randn(1, HKV, chunk, D)
        q = torch.randn(1, HQV, chunk, D)
        pos = torch.arange(context - remaining, context - remaining + chunk)
        for st in streams:
            st.append(k, v)
        for st in streams:
            st.attend(q, pos, scaling=scale, exact=not args.prune)
        remaining -= chunk
    prefill_s = time.perf_counter() - t0

    # --- decode ---
    steps = args.steps
    t0 = time.perf_counter()
    for step in range(steps):
        pos_n = context + step
        k = torch.randn(1, HKV, 1, D)
        v = torch.randn(1, HKV, 1, D)
        q = torch.randn(1, HQV, 1, D)
        for st in streams:
            st.append(k, v)
        for st in streams:
            st.attend(q, torch.tensor([pos_n]), scaling=scale, exact=not args.prune)
    decode_s = time.perf_counter() - t0

    kv_bytes = {"sink": 0, "hot": 0, "l4_ram": 0, "l4_disk": 0}
    for st in streams:
        for k_, b in st.kv_bytes().items():
            kv_bytes[k_] += b
    for st in streams:
        st.close()
    return {
        "context": context,
        "prefill_tok_s": context / prefill_s,
        "decode_tok_s": steps / decode_s,
        "kv_mib": {k: round(b / 1024 / 1024, 2) for k, b in kv_bytes.items()},
        "mode": "exact" if not args.prune else "pruned",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", type=int, nargs="+", default=[1024, 4096, 16384],
                    help="Context sizes to benchmark (default: 1024 4096 16384).")
    ap.add_argument("--hot-window", type=int, default=1024,
                    help="Hot-ring tokens per stream (default: 1024).")
    ap.add_argument("--streams", type=int, default=N_STREAMS,
                    help=f"Parallel KV streams (default: {N_STREAMS}, the Nanbeige4.3-3B count).")
    ap.add_argument("--sinks", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--top-blocks", type=int, default=24)
    ap.add_argument("--midpoint-blocks", type=int, default=24)
    ap.add_argument("--top-tokens", type=int, default=512)
    ap.add_argument("--refresh-interval", type=int, default=16)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--steps", type=int, default=48, help="Decode steps to time (default: 48).")
    ap.add_argument("--exact", action="store_true", help="Exact mode (attend every cold block).")
    ap.add_argument("--prune", action="store_true", help="Force pruned mode even with --exact.")
    ap.add_argument("--nvme-dir", type=str, default=None, help="Spill L4 to this directory (disk mode).")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    threads = configure_cpu_threads(args.threads)
    print(
        f"HorizonKV torch-GQA bench | {args.streams} streams x (hkv={HKV}, hq={HQV}, d={D}) "
        f"| {threads} torch threads | mode={'exact' if not args.prune else 'pruned'} "
        f"| hot_window={args.hot_window} | L4={'disk: ' + args.nvme_dir if args.nvme_dir else 'RAM'}"
    )
    hdr = f"{'context':>8} | {'prefill tok/s':>13} | {'decode tok/s':>12} | {'hot MiB':>8} | {'L4 RAM MiB':>10} | {'L4 disk MiB':>11}"
    print(hdr)
    print("-" * len(hdr))
    for ctx in args.context:
        r = bench_one(ctx, args.hot_window, args, args.nvme_dir)
        print(
            f"{r['context']:>8} | {r['prefill_tok_s']:>13.1f} | {r['decode_tok_s']:>12.2f} | "
            f"{r['kv_mib']['hot']:>8.2f} | {r['kv_mib']['l4_ram']:>10.2f} | {r['kv_mib']['l4_disk']:>11.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
