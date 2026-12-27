"""HorizonKV CLI (`hkv`): zero-friction runner, chat, OpenAI server, universal wrapper, and TensorFold launcher."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import horizonkv
try:
    from horizonkv.attach import attach, cache_stats, close_cache
except ImportError:
    attach = None  # type: ignore[assignment]
    cache_stats = None  # type: ignore[assignment]
    close_cache = None  # type: ignore[assignment]


def get_sitehook_dir() -> Path:
    """Return the absolute path to `horizonkv/sitehook` containing `sitecustomize.py`."""
    return (Path(__file__).resolve().parent / "sitehook").resolve()


def build_wrap_env(
    *,
    nvme_dir: Optional[str | Path] = None,
    l4_frac: float = 0.50,
    hot_window: int = 512,
    l2_slots: int = 256,
    refresh_interval: int = 16,
    head_profiles: Optional[str | Path] = None,
    quiet: bool = False,
    base_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment with `PYTHONPATH` prepended by sitehook + `HKV_BOLT_ON=1`."""
    env = dict(os.environ if base_env is None else base_env)
    hook_dir = str(get_sitehook_dir())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if hook_dir not in parts:
        parts.insert(0, hook_dir)
    # Also ensure repo/package root is importable if running from editable/source tree
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    if pkg_parent not in parts:
        parts.append(pkg_parent)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["HKV_BOLT_ON"] = "1"
    env["HKV_L4_FRAC"] = str(float(l4_frac))
    env["HKV_HOT_WINDOW"] = str(int(hot_window))
    env["HKV_L2_SLOTS"] = str(int(l2_slots))
    env["HKV_REFRESH_INTERVAL"] = str(int(refresh_interval))
    if nvme_dir is not None and str(nvme_dir).strip():
        env["HKV_NVME_DIR"] = str(Path(nvme_dir).expanduser())
    else:
        env.pop("HKV_NVME_DIR", None)
    if head_profiles is not None and str(head_profiles).strip():
        env["HKV_HEAD_PROFILES"] = str(Path(head_profiles).expanduser())
    if quiet:
        env["HKV_QUIET"] = "1"
    return env


def _resolve_tf_bin(bin_name: str) -> str:
    p = Path(bin_name).expanduser()
    if p.is_file():
        return str(p)
    found = shutil.which(bin_name)
    if found:
        return found
    return bin_name


def build_tf_command(
    *,
    bin_name: str = "mlx_tf",
    nvme_dir: Optional[str | Path] = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct TensorFold (`mlx_tf` / `qwen4`) command with `--horizon-kv <dir>` auto-injected."""
    resolved = _resolve_tf_bin(bin_name)
    args = list(extra_args)
    if args and args[0] == "--":
        args = args[1:]

    has_hkv_flag = any(
        a == "--horizon-kv" or a.startswith("--horizon-kv=")
        for a in args
    )
    cmd = [resolved]
    if not has_hkv_flag:
        target_dir = (
            Path(nvme_dir).expanduser()
            if (nvme_dir is not None and str(nvme_dir).strip())
            else Path(tempfile.gettempdir()) / "horizonkv_tf"
        )
        cmd.extend(["--horizon-kv", str(target_dir)])
    cmd.extend(args)
    return cmd


def _register_qwen4_safe(model_id: str = "") -> bool:
    try:
        from palimpsest.mlx_x0.qwen4_hkv import register_qwen4_mlx

        ok = register_qwen4_mlx()
        if not ok and "qwen4" in model_id.lower():
            print(
                "[HorizonKV] Warning: installed mlx-lm does not expose qwen4_exp / MODEL_REMAPPING. "
                "Install the tested revision in constraints-apple-silicon.txt for Qwen4 support.",
                file=sys.stderr,
            )
        return bool(ok)
    except Exception as exc:
        if "qwen4" in model_id.lower():
            print(
                f"[HorizonKV] Warning: Qwen4 registration failed ({exc}). "
                "See constraints-apple-silicon.txt for the tested mlx-lm revision.",
                file=sys.stderr,
            )
        return False


def _peak_gpu_gib() -> float:
    try:
        import mlx.core as mx

        return float(mx.get_peak_memory()) / float(1024**3)
    except Exception:
        return 0.0


def _format_prompt(tokenizer: Any, prompt: str, system: Optional[str], use_chat_template: bool) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def _encode_chat_prompt_ids(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> list[int]:
    """Format `messages` and tokenize cleanly without injecting duplicate BOS tokens."""
    if getattr(tokenizer, "chat_template", None):
        prompt_str = tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_str = (
            "\n".join(f"{m['role'].title()}: {m['content']}" for m in messages) + "\nAssistant:"
        )
    bos = getattr(tokenizer, "bos_token", None)
    add_special = (bos is None) or (not isinstance(bos, str)) or (not prompt_str.startswith(bos))
    return [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=add_special)]


def _plan_chat_turn_ids(
    full_ids: Sequence[int],
    cached_ids: Sequence[int],
    cache_offset: int,
) -> tuple[list[int], bool]:
    """Compute exact incremental token-ID delta for multi-turn KV reuse.

    Returns `(delta_ids, reuse_cache)`. Only reuses the existing KV cache when
    `cache_offset == len(cached_ids)` AND `full_ids` strictly extends `cached_ids`
    token-for-token; otherwise requests a clean cache reset.
    """
    n_cached = len(cached_ids)
    full_list = [int(t) for t in full_ids]
    if (
        n_cached > 0
        and int(cache_offset) == n_cached
        and len(full_list) > n_cached
        and full_list[:n_cached] == list(cached_ids)
    ):
        return full_list[n_cached:], True
    return full_list, False


def _record_chat_turn_committed_ids(
    prompt_prefix_ids: Sequence[int],
    streamed_responses: Sequence[Any],
    actual_cache_offset: int,
) -> list[int]:
    """Reconstruct exact token IDs committed inside `prompt_cache` after `stream_generate`.

    In `mlx_lm.generate.generate_step`, 1-step lookahead commits every yielded token
    (including the EOS token on `finish_reason == "stop"` AND the final token on
    `finish_reason == "length"`) into `prompt_cache`. Validating against `actual_cache_offset`
    keeps multi-turn token tracking exact across both stop/length finishes and future mlx_lm changes.
    """
    gen_ids: list[int] = []
    for resp in streamed_responses:
        tok = getattr(resp, "token", None)
        if tok is not None:
            gen_ids.append(int(tok))
    committed = [int(t) for t in prompt_prefix_ids] + gen_ids
    off = int(actual_cache_offset)
    if off == len(committed):
        return committed
    if gen_ids and off == len(committed) - 1:
        # Fallback if a backend stopped without committing the final lookahead token
        return committed[:-1]
    if off == len(prompt_prefix_ids):
        return [int(t) for t in prompt_prefix_ids]
    # Offset diverged unexpectedly: force clean re-prefill on next turn instead of silent drift
    return []


def _cmd_run(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe(args.model)
    mx.reset_peak_memory()

    print(f"[HorizonKV] Loading {args.model} ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Attached ({info.get('family', '?')}, "
        f"{info.get('patched_layers', '?')} layers, L4={info.get('nvme_dir') or 'RAM'})",
        file=sys.stderr,
    )

    prompt_text = _format_prompt(tokenizer, args.prompt, args.system, not args.no_chat_template)
    caches = model.make_cache()
    sampler = make_sampler(temp=float(args.temp))

    last_resp = None
    try:
        for resp in stream_generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=int(args.max_tokens),
            sampler=sampler,
            prompt_cache=caches,
            prefill_step_size=int(args.prefill_step_size),
        ):
            print(resp.text, end="", flush=True)
            last_resp = resp
        print()

        stats = cache_stats(caches)
        peak_gib = _peak_gpu_gib()
        prompt_tps = getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0
        gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
        gen_toks = getattr(last_resp, "generation_tokens", 0) if last_resp else 0
        prompt_toks = getattr(last_resp, "prompt_tokens", 0) if last_resp else 0
        print(
            f"\n[HorizonKV Telemetry] "
            f"Tokens: {prompt_toks} prompt + {gen_toks} gen | "
            f"GPU KV: {stats['gpu_kv_mib']:.2f} MiB | "
            f"L4 Host: {stats['l4_host_mib']:.4f} MiB | "
            f"L4 NVMe: {stats['l4_nvme_mib']:.2f} MiB | "
            f"Peak GPU: {peak_gib:.2f} GiB | "
            f"Speed: {prompt_tps:.1f} prefill / {gen_tps:.1f} tok/s",
            file=sys.stderr,
        )
    finally:
        close_cache(caches)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe(args.model)
    mx.reset_peak_memory()

    print(f"[HorizonKV] Loading {args.model} for interactive chat ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Ready ({info.get('family', '?')}, {info.get('patched_layers', '?')} layers, "
        f"L4={info.get('nvme_dir') or 'RAM'}). Commands: /clear, /stats, /quit",
        file=sys.stderr,
    )

    sampler = make_sampler(temp=float(args.temp))
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    caches = model.make_cache()
    cached_ids: list[int] = []

    try:
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                close_cache(caches)
                caches = model.make_cache()
                cached_ids = []
                messages = [{"role": "system", "content": args.system}] if args.system else []
                print("[HorizonKV] Cache cleared.", file=sys.stderr)
                continue
            if user_text == "/stats":
                st = cache_stats(caches)
                print(
                    f"[HorizonKV] Offset: {st['offset']} | GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                    f"L4 Host: {st['l4_host_mib']:.4f} MiB | L4 NVMe: {st['l4_nvme_mib']:.2f} MiB | "
                    f"Peak GPU: {_peak_gpu_gib():.2f} GiB",
                    file=sys.stderr,
                )
                continue

            messages.append({"role": "user", "content": user_text})
            full_ids = _encode_chat_prompt_ids(tokenizer, messages)

            # Incremental multi-turn reuse in exact token-ID space: never pass raw str slices
            # (which would trigger add_special_tokens=True / double-BOS mid-conversation!).
            delta_ids, reuse = _plan_chat_turn_ids(
                full_ids, cached_ids, cache_stats(caches)["offset"]
            )
            if not reuse:
                close_cache(caches)
                caches = model.make_cache()
                cached_ids = []
                delta_ids = full_ids

            print("Assistant> ", end="", flush=True)
            reply_parts: list[str] = []
            turn_resps: list[Any] = []
            last_resp = None
            for resp in stream_generate(
                model,
                tokenizer,
                prompt=delta_ids,
                max_tokens=int(args.max_tokens),
                sampler=sampler,
                prompt_cache=caches,
                prefill_step_size=int(args.prefill_step_size),
            ):
                print(resp.text, end="", flush=True)
                reply_parts.append(resp.text)
                turn_resps.append(resp)
                last_resp = resp
            print()
            reply_text = "".join(reply_parts)
            messages.append({"role": "assistant", "content": reply_text})

            st = cache_stats(caches)
            cached_ids = _record_chat_turn_committed_ids(
                cached_ids + delta_ids, turn_resps, st["offset"]
            )
            gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
            print(
                f"[HorizonKV] GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                f"L4 Host: {st['l4_host_mib']:.4f} MiB | "
                f"L4 NVMe: {st['l4_nvme_mib']:.2f} MiB | "
                f"Peak GPU: {_peak_gpu_gib():.2f} GiB | {gen_tps:.1f} tok/s",
                file=sys.stderr,
            )
    finally:
        close_cache(caches)
    return 0


def _cmd_serve(args: argparse.Namespace, extra: Sequence[str]) -> int:
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        *extra,
    ]
    print(
        f"[HorizonKV] Starting OpenAI-compatible server on http://{args.host}:{args.port} "
        f"(model={args.model}, L4={args.nvme_dir or 'RAM'})",
        file=sys.stderr,
    )
    return subprocess.call(cmd, env=env)


def _cmd_wrap(args: argparse.Namespace, cmd: Sequence[str]) -> int:
    command = list(cmd)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Error: `hkv wrap` requires a command after `--` (e.g. `hkv wrap -- python app.py`).", file=sys.stderr)
        return 2
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        quiet=args.quiet,
    )
    return subprocess.call(command, env=env)


def _cmd_tf(args: argparse.Namespace, extra: Sequence[str]) -> int:
    cmd = build_tf_command(bin_name=args.bin, nvme_dir=args.nvme_dir, extra_args=extra)
    bin_path = cmd[0]
    if not Path(bin_path).is_file() and shutil.which(bin_path) is None:
        print(
            f"Error: TensorFold binary {bin_path!r} not found in PATH. "
            f"Build TensorFold (`zig build -Doptimize=ReleaseFast`) or pass `--bin /path/to/{args.bin}`.",
            file=sys.stderr,
        )
        return 127
    # Ensure NVMe target directory exists if we injected --horizon-kv
    if "--horizon-kv" in cmd:
        idx = cmd.index("--horizon-kv")
        if idx + 1 < len(cmd):
            Path(cmd[idx + 1]).mkdir(parents=True, exist_ok=True)
    return subprocess.call(cmd)


# --------------------------------------------------------------------------------------
# PyTorch / Windows-CPU backend (horizonkv.torch_gqa)
# --------------------------------------------------------------------------------------


def _resolve_torch_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(name)


def _torch_dtype(name: str):
    import torch

    return {
        "auto": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }[name]


def _load_torch_model(args: argparse.Namespace):
    """Load a (Nanbeige/Llama-family) HF model + tokenizer for CPU inference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_torch_device(args.device)
    dtype = _torch_dtype(args.dtype)
    load_kwargs = dict(trust_remote_code=True, low_cpu_mem_usage=True)
    try:
        # transformers>=4.56 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, **load_kwargs)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    return model, tokenizer, device


def _hkv_torch_cfg(args: argparse.Namespace):
    from horizonkv.torch_gqa import HorizonGQAConfig

    return HorizonGQAConfig(
        n_sink=int(args.sinks),
        hot_window=int(args.hot_window),
        block_size=int(args.block_size),
        top_blocks_per_head=None if args.exact or args.top_blocks == 0 else int(args.top_blocks),
        midpoint_blocks_per_head=int(args.midpoint_blocks),
        top_tokens=int(args.top_tokens),
        refresh_interval=int(args.refresh_interval),
    )


def _telemetry(runtime, timing: dict, gen_tokens: int) -> str:
    st = runtime.stats()
    kv = st["kv_mib"]
    pre = timing["prompt_tokens"] / max(timing["prefill_s"], 1e-9)
    dec = gen_tokens / max(timing["decode_s"], 1e-9)
    return (
        f"[HorizonKV Telemetry] Tokens: {timing['prompt_tokens']} prompt + {gen_tokens} gen | "
        f"KV RAM: sink {kv['sink']:.2f} + hot {kv['hot']:.2f} + L4 {kv['l4_ram']:.2f} MiB | "
        f"L4 NVMe: {kv['l4_disk']:.2f} MiB | blocks: {st['blocks']} | "
        f"Speed: {pre:.1f} prefill / {dec:.2f} tok/s decode"
    )


class _IdTokenizer:
    """Tokenizer adapter that keeps exact token-id bookkeeping for chats."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)

    def encode_ids(self, messages, add_generation_prompt=True) -> list[int]:
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
            )
        else:
            text = "\n".join(f"{m['role'].title()}: {m['content']}" for m in messages) + "\nAssistant:"
        bos = getattr(self.tok, "bos_token", None)
        add_special = (bos is None) or (not isinstance(bos, str)) or (not text.startswith(bos))
        return [int(t) for t in self.tok.encode(text, add_special_tokens=add_special)]

    def decode(self, ids, skip_special_tokens=True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)


def _cmd_run_torch(args: argparse.Namespace) -> int:
    import torch
    from horizonkv.torch_gqa import attach_hf_gqa, detach_hf_gqa, generate_hkv

    from horizonkv.torch_gqa import configure_cpu_threads

    threads = configure_cpu_threads(args.threads)
    model, tokenizer, device = _load_torch_model(args)
    cfg = _hkv_torch_cfg(args)
    print(
        f"[HorizonKV] torch backend: {args.model} on {device} "
        f"({threads} threads, dtype={args.dtype}, sinks={cfg.n_sink}, hot={cfg.hot_window}, "
        f"blocks={cfg.block_size}, mode={'exact' if cfg.top_blocks_per_head is None else 'pruned'}, "
        f"L4={args.nvme_dir or 'RAM'})",
        file=sys.stderr,
    )
    runtime = attach_hf_gqa(model, nvme_dir=args.nvme_dir, cfg=cfg, device=device)
    try:
        enc = _IdTokenizer(tokenizer)
        if getattr(tokenizer, "chat_template", None) and not args.no_chat_template:
            if args.system:
                messages = [
                    {"role": "system", "content": args.system},
                    {"role": "user", "content": args.prompt},
                ]
            else:
                messages = [{"role": "user", "content": args.prompt}]
            ids = enc.encode_ids(messages)
        else:
            ids = tokenizer(args.prompt, return_tensors="pt").input_ids
        input_ids = ids.to(device) if hasattr(ids, "to") else torch.tensor([ids], dtype=torch.long, device=device)

        res = generate_hkv(
            model,
            enc,
            input_ids=input_ids,
            max_new_tokens=int(args.max_tokens),
            prefill_chunk=int(args.prefill_chunk),
            temperature=float(args.temp),
            top_p=float(args.top_p),
            top_k=int(args.top_k),
            eos_token_id=enc.eos_token_id,
            runtime=runtime,
        )
        print(res["text"])
        print(_telemetry(runtime, res["timing"], len(res["token_ids"])), file=sys.stderr)
    finally:
        detach_hf_gqa(model)
        runtime.close()
    return 0


def _cmd_chat_torch(args: argparse.Namespace) -> int:
    import torch
    from horizonkv.torch_gqa import (
        attach_hf_gqa,
        configure_cpu_threads,
        detach_hf_gqa,
        generate_hkv,
    )

    threads = configure_cpu_threads(args.threads)
    model, tokenizer, device = _load_torch_model(args)
    enc = _IdTokenizer(tokenizer)
    cfg = _hkv_torch_cfg(args)

    def _attach():
        return attach_hf_gqa(model, nvme_dir=args.nvme_dir, cfg=cfg, device=device)

    runtime = _attach()
    print(
        f"[HorizonKV] torch chat ready: {args.model} on {device} ({threads} threads, "
        f"sinks={cfg.n_sink}, hot={cfg.hot_window}, L4={args.nvme_dir or 'RAM'}). "
        "Commands: /clear, /stats, /quit",
        file=sys.stderr,
    )

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    cached_ids: list[int] = []

    try:
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                runtime.close()
                detach_hf_gqa(model)
                runtime = _attach()
                cached_ids = []
                messages = [{"role": "system", "content": args.system}] if args.system else []
                print("[HorizonKV] Cache cleared.", file=sys.stderr)
                continue
            if user_text == "/stats":
                st = runtime.stats()
                kv = st["kv_mib"]
                print(
                    f"[HorizonKV] Offset: {st['total_tokens']} | streams: {st['streams']} | "
                    f"KV RAM: sink {kv['sink']:.2f} + hot {kv['hot']:.2f} + L4 {kv['l4_ram']:.2f} MiB | "
                    f"L4 NVMe: {kv['l4_disk']:.2f} MiB | blocks: {st['blocks']}",
                    file=sys.stderr,
                )
                continue

            messages.append({"role": "user", "content": user_text})
            full_ids = enc.encode_ids(messages)
            # incremental multi-turn KV reuse: continue only when the new turn
            # strictly extends the cached token prefix
            if cached_ids and full_ids[: len(cached_ids)] == cached_ids:
                delta_ids = full_ids[len(cached_ids) :]
            else:
                runtime.close()
                detach_hf_gqa(model)
                runtime = _attach()
                cached_ids = []
                delta_ids = full_ids
            input_ids = torch.tensor([delta_ids], dtype=torch.long, device=device)

            print("Assistant> ", end="", flush=True)
            try:
                res = generate_hkv(
                    model,
                    enc,
                    input_ids=input_ids,
                    max_new_tokens=int(args.max_tokens),
                    prefill_chunk=int(args.prefill_chunk),
                    temperature=float(args.temp),
                    top_p=float(args.top_p),
                    top_k=int(args.top_k),
                    eos_token_id=enc.eos_token_id,
                    runtime=runtime,
                )
            except RuntimeError as exc:  # stream desync (e.g. edited history)
                print(f"\n[HorizonKV] recoverable failure ({exc}); resetting cache...", file=sys.stderr)
                runtime.close()
                detach_hf_gqa(model)
                runtime = _attach()
                cached_ids = []
                messages.pop()
                continue
            print(res["text"])
            messages.append({"role": "assistant", "content": res["text"]})
            cached_ids = full_ids + res["token_ids"]
            print(_telemetry(runtime, res["timing"], len(res["token_ids"])), file=sys.stderr)
    finally:
        runtime.close()
        detach_hf_gqa(model)
    return 0


def format_info() -> str:
    """Format HorizonKV installation, probed backend capabilities, and adapter status."""
    mlx_ver = "not installed"
    mlx_lm_ver = "not installed"
    metal_status = "unavailable"
    device_str = "unknown"
    qwen4_status = "UNAVAILABLE (requires mlx-lm with qwen4_exp; see constraints-apple-silicon.txt)"
    torch_status = "not installed (optional: pip install -e '.[cuda]')"
    vllm_status = "not installed (standalone protocol fallback active)"

    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "installed")
        device_str = str(mx.default_device())
        try:
            info = mx.device_info()
            arch = info.get("architecture", "Apple Silicon")
            max_mem_gib = info.get("memory_size", 0) / float(1024**3)
            metal_status = f"active ({arch}, {max_mem_gib:.1f} GiB unified)"
        except Exception:
            metal_status = "active" if "gpu" in device_str.lower() else "cpu-only"
    except Exception:
        pass

    try:
        import mlx_lm

        mlx_lm_ver = getattr(mlx_lm, "__version__", "installed")
        try:
            from mlx_lm.models import MODEL_REMAPPING  # noqa: F401
            from mlx_lm.models import qwen4_exp  # noqa: F401

            qwen4_status = "OK (qwen4_exp + MODEL_REMAPPING available)"
        except Exception:
            pass
    except Exception:
        pass

    try:
        import torch

        cuda_s = f"CUDA {torch.version.cuda} ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU-only"
        torch_status = f"OK ({torch.__version__}, {cuda_s})"
    except Exception:
        pass

    torch_gqa_status = "not installed (pip install -e '.[windows]')"
    try:
        from horizonkv import torch_gqa as _tg  # noqa: F401

        torch_gqa_status = "OK (Llama, Qwen2/3, Mistral, Nanbeige4.3 looped GQA; batch 1)"
    except Exception:
        pass

    try:
        import vllm  # type: ignore[import-not-found]

        vllm_status = f"OK ({getattr(vllm, '__version__', 'installed')})"
    except Exception:
        pass

    mlx_ok = "OK" if (mlx_ver != "not installed" and mlx_lm_ver != "not installed") else "UNAVAILABLE"
    lines = [
        f"HorizonKV v{horizonkv.__version__}  (O(1) GPU VRAM + O(1) Host RAM + O(T) NVMe L4)",
        f"  Python       : {platform.python_version()} ({platform.system()} {platform.machine()})",
        f"  MLX          : {mlx_ver}  |  mlx-lm: {mlx_lm_ver}",
        f"  Metal Device : {device_str}  ({metal_status})",
        f"  PyTorch/CUDA : {torch_status}",
        f"  vLLM         : {vllm_status}",
        f"  Direct-I/O   : macOS F_NOCACHE / Linux POSIX_FADV_DONTNEED / Windows lock-guarded positional I/O",
        f"  Sitehook     : {get_sitehook_dir() / 'sitecustomize.py'}",
        "",
        "Probed Engine Adapters:",
        f"  1. MLX Standard GQA   [{mlx_ok}] (Llama, Qwen2, Qwen3, Mistral, Gemma3, Phi3)",
        "     -> HorizonGQACache + Metal int8 FlashDecoding + NVMe Direct-I/O L4",
        f"  2. MLX Sparse MoE     [{mlx_ok}] (Qwen3-MoE, Mixtral)",
        "     -> HorizonGQACache + Tomography-Compiled Per-Group L2/L4",
        f"  3. MLX Hybrid QSA     [{qwen4_status}]",
        "     -> HorizonQwen4LayerCache + QD=16 NVMe Direct-I/O L4",
        f"  4. MLX Latent MLA     [{mlx_ok}] (DeepSeek-V2, DeepSeek-V3, R1, Kimi-K2)",
        "     -> HorizonMLACache + Absorbed-Space B=16 Box-Bound NVMe Direct-I/O L4",
        f"  5. PyTorch / CUDA MLA [{'OK' if torch_status.startswith('OK') else 'OPTIONAL'}] (DeepSeek-V2, DeepSeek-V3, R1, Kimi-K2)",
        "     -> horizonkv.torch_mla.TorchHorizonMLACache + Persistent NVMe Sessions",
        f"  6. PyTorch GQA (Win)  [{torch_gqa_status}]",
        "     -> horizonkv.torch_gqa + `hkv run/chat --backend torch --device cpu` (Windows laptops, batch 1)",
        f"  7. vLLM v1 Connector  [{'OK' if torch_status.startswith('OK') else 'OPTIONAL'}] (full_restore KVConnectorBase_V1)",
        "     -> horizonkv.vllm_connector.HorizonKVConnector",
        "  8. TensorFold Zig     [CLI] (mlx_tf, qwen4)",
        "     -> `hkv tf` auto-injecting `--horizon-kv <dir>` Direct-I/O L4",
    ]
    return "\n".join(lines)


def _add_common_hkv_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--nvme-dir",
        type=str,
        default=None,
        help="Directory for O(T) NVMe Direct-I/O L4 store (macOS F_NOCACHE / Linux POSIX_FADV_DONTNEED; Windows lock-guarded positional I/O; RAM if omitted).",
    )
    p.add_argument("--hot-window", type=int, default=512, help="L1_hot sliding window tokens (default: 512).")
    p.add_argument("--l2-slots", type=int, default=256, help="Per-KV-group int8 L2 slots for GQA models (default: 256).")
    p.add_argument("--l4-frac", type=float, default=0.50, help="Fraction of GQA KV groups with L4 cold archive (default: 0.50).")
    p.add_argument("--refresh-interval", type=int, default=16, help="Decode working-set L4 refresh interval (default: 16).")
    p.add_argument("--head-profiles", type=str, default=None, help="Optional tomography head_profiles.json for GQA compilation.")


def _add_torch_hkv_args(p: argparse.ArgumentParser) -> None:
    """Backend / CPU-speed knobs for the pure-PyTorch (Windows laptop) path."""
    p.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                   help="Inference backend: mlx (Apple) or torch (Windows / CPU / CUDA). Default: auto.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="torch device (default: auto = cuda if available else cpu).")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float32", "float16"], default="auto",
                   help="Weight dtype (default: auto = bfloat16; use float32 on CPUs without bf16 acceleration).")
    p.add_argument("--threads", type=int, default=0,
                   help="torch intra-op threads (default: HKV_TORCH_THREADS or physical cores).")
    p.add_argument("--sinks", type=int, default=4, help="L0 attention-sink tokens per stream (default: 4).")
    p.add_argument("--block-size", type=int, default=16, help="L4 cold block size B in tokens (default: 16).")
    p.add_argument("--top-blocks", type=int, default=24,
                   help="DC-Box upper-bound blocks per kv-head per query (0 or --exact = exact mode).")
    p.add_argument("--midpoint-blocks", type=int, default=24, help="DC-Box midpoint blocks per kv-head (default: 24).")
    p.add_argument("--top-tokens", type=int, default=512, help="Decode cold working-set token budget (default: 512).")
    p.add_argument("--exact", action="store_true",
                   help="Exact mode: attend every cold block (identical to full-KV attention over the int8 store).")
    p.add_argument("--prefill-chunk", type=int, default=256, help="Chunked-prefill chunk size in tokens (default: 256).")
    p.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling (torch backend).")
    p.add_argument("--top-k", type=int, default=20, help="Top-k sampling (torch backend).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkv",
        description="HorizonKV: O(1)-VRAM & O(1)-Host-RAM attention with O(T) NVMe Direct-I/O L4 for MLX & TensorFold.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # hkv run
    p_run = sub.add_parser("run", help="Load any MLX or PyTorch model with HorizonKV bolted on and generate.")
    p_run.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_run.add_argument("--prompt", "-p", type=str, required=True, help="Input prompt text.")
    p_run.add_argument("--max-tokens", "-m", type=int, default=256, help="Maximum tokens to generate.")
    p_run.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy).")
    p_run.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_run.add_argument("--no-chat-template", action="store_true", help="Send raw prompt without chat template.")
    p_run.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size, MLX (default: 512).")
    _add_common_hkv_args(p_run)
    _add_torch_hkv_args(p_run)

    # hkv chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat with live HorizonKV telemetry (MLX or torch/CPU).")
    p_chat.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_chat.add_argument("--max-tokens", "-m", type=int, default=512, help="Max tokens per turn.")
    p_chat.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (default: 0.6).")
    p_chat.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_chat.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size, MLX (default: 512).")
    _add_common_hkv_args(p_chat)
    _add_torch_hkv_args(p_chat)

    # hkv serve
    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible mlx_lm.server with HorizonKV bolted on.")
    p_serve.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    _add_common_hkv_args(p_serve)

    # hkv wrap
    p_wrap = sub.add_parser("wrap", help="Run any command with HorizonKV sitehook bolted on automatically.")
    _add_common_hkv_args(p_wrap)
    p_wrap.add_argument("--quiet", action="store_true", help="Suppress HorizonKV stderr bolt-on banner.")
    p_wrap.add_argument("wrapped_cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with `--`).")

    # hkv tf
    p_tf = sub.add_parser("tf", help="Launch TensorFold (`mlx_tf` or `qwen4`) with `--horizon-kv` injected.")
    p_tf.add_argument("--bin", type=str, default="mlx_tf", help="TensorFold binary name or path (default: mlx_tf).")
    p_tf.add_argument("--nvme-dir", type=str, default=None, help="NVMe directory passed to `--horizon-kv`.")

    # hkv info
    sub.add_parser("info", help="Show HorizonKV version, MLX/Metal status, and supported engine adapters.")

    return parser


def _prefer_torch_backend(args: argparse.Namespace) -> bool:
    """True when the torch/CPU backend should serve this run/chat command."""
    if args.backend == "torch":
        return True
    if args.backend == "mlx":
        return False
    try:
        import mlx_lm  # noqa: F401

        return False
    except ImportError:
        return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # For `wrap`, split cleanly at `--` so child flags like `--nvme-dir` or `--model` are never stolen
    if raw_argv and raw_argv[0] == "wrap" and "--" in raw_argv:
        sep = raw_argv.index("--")
        args = parser.parse_args(raw_argv[:sep])
        return _cmd_wrap(args, raw_argv[sep + 1 :])

    # For `serve` and `tf`, allow arbitrary pass-through arguments to the downstream server/binary
    if raw_argv and raw_argv[0] in ("serve", "tf"):
        args, extra = parser.parse_known_args(raw_argv)
        if args.command == "serve":
            return _cmd_serve(args, extra)
        return _cmd_tf(args, extra)

    args = parser.parse_args(raw_argv)
    if args.command == "info":
        print(format_info())
        return 0
    if args.command == "run":
        if _prefer_torch_backend(args):
            return _cmd_run_torch(args)
        return _cmd_run(args)
    if args.command == "chat":
        if _prefer_torch_backend(args):
            return _cmd_chat_torch(args)
        return _cmd_chat(args)
    if args.command == "wrap":
        return _cmd_wrap(args, args.wrapped_cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
