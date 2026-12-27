"""End-to-end attach tests with a real (tiny, random-init) HF Llama model.

Proves the whole stack on CPU without any network download:
  * attach_hf_gqa patches every attention module and the NullCache facade
    drives correct ``cache_position`` bookkeeping,
  * patched forward logits == stock eager-attention logits (fp32, no L4
    spill: bitwise-identical math up to einsum/matmul rounding),
  * long contexts force int8 L4 spill and stay within quantization noise,
  * ``generate_hkv`` greedy decoding matches ``model.generate`` greedy,
  * chunked prefill == one-shot prefill,
  * ``model.generate`` works directly with the facade as past_key_values.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from horizonkv.torch_gqa import (
    HorizonGQAConfig,
    attach_hf_gqa,
    detach_hf_gqa,
    generate_hkv,
)

from transformers import LlamaConfig, LlamaForCausalLM


def build_tiny_llama(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        attn_implementation="eager",
        torch_dtype=torch.float32,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def make_ids(n: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, 1000, (1, n), generator=g)


def test_attach_patches_all_attention():
    model = build_tiny_llama()
    n_attn = sum(1 for _, m in model.named_modules() if type(m).__name__ == "LlamaAttention")
    runtime = attach_hf_gqa(model)
    try:
        assert len(runtime.wrapped) == n_attn == 2
        assert runtime.num_loops == 1
        assert runtime.num_cache_layers == 2
        assert len(runtime.streams) == 0  # streams are created lazily
    finally:
        detach_hf_gqa(model)
    assert all(
        getattr(m, "_hkv_orig_forward", None) is None for _, m in model.named_modules()
    )


def test_forward_logits_parity_no_l4():
    """Context fits the hot ring -> fp32 everywhere -> parity to ~1e-5."""
    model = build_tiny_llama()
    ids = make_ids(96)
    with torch.inference_mode():
        ref = model(input_ids=ids).logits

    runtime = attach_hf_gqa(
        model, cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                                    top_blocks_per_head=None)
    )
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 1e-4, f"logits parity err {err}"
        assert runtime.cache.get_seq_length() == 96
        assert set(runtime.streams.keys()) == {0, 1}
        for st in runtime.streams.values():
            assert st.n_blocks == 0  # nothing spilled
    finally:
        detach_hf_gqa(model)


def test_forward_logits_parity_with_l4_spill():
    """Tiny hot window forces int8 L4 spill; parity within quantization noise."""
    model = build_tiny_llama()
    ids = make_ids(320)
    with torch.inference_mode():
        ref = model(input_ids=ids).logits

    runtime = attach_hf_gqa(
        model, cfg=HorizonGQAConfig(n_sink=4, hot_window=48, block_size=16,
                                    top_blocks_per_head=None)
    )
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 0.15, f"L4 spill parity err {err}"
        blocks = {st.n_blocks for st in runtime.streams.values()}
        assert all(b > 0 for b in blocks), "expected L4 spill"
    finally:
        detach_hf_gqa(model)


def test_incremental_decode_parity():
    """Prefill + token-by-token decode matches a one-shot forward."""
    model = build_tiny_llama()
    ids = make_ids(200)
    with torch.inference_mode():
        ref = model(input_ids=ids).logits[:, -1:, :]

    runtime = attach_hf_gqa(
        model, cfg=HorizonGQAConfig(n_sink=4, hot_window=32, block_size=16,
                                    top_blocks_per_head=None)
    )
    try:
        with torch.inference_mode():
            # chunked prefill 64
            for s in range(0, 192, 64):
                model(input_ids=ids[:, s : s + 64], past_key_values=runtime.cache, use_cache=True)
            # decode the rest one at a time
            for t in range(192, 200):
                out = model(input_ids=ids[:, t : t + 1], past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 0.15, f"incremental parity err {err}"
        assert runtime.cache.get_seq_length() == 200
    finally:
        detach_hf_gqa(model)


def test_generate_hkv_greedy_matches_model_generate():
    model = build_tiny_llama(seed=3)
    ids = make_ids(64, seed=7)

    with torch.inference_mode():
        stock = model.generate(ids, max_new_tokens=24, do_sample=False,
                              pad_token_id=0, eos_token_id=None)
    stock_ids = stock[0, ids.shape[1]:].tolist()

    from transformers import AutoTokenizer  # noqa: F401  (tokenizer optional below)
    runtime = attach_hf_gqa(
        model, cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                                    top_blocks_per_head=None)
    )
    try:
        class _Tok:
            """Minimal tokenizer shim: generate_hkv only needs encode/decode."""
            bos_token_id = 1
            eos_token_id = 2

            def __call__(self, text, return_tensors=None):
                raise AssertionError("input_ids path should be used")

            def decode(self, toks, skip_special_tokens=True):
                return "".join(chr(65 + (t % 26)) for t in toks)

        res = generate_hkv(model, _Tok(), input_ids=ids, max_new_tokens=24,
                           temperature=0.0, do_sample=False, eos_token_id=None,
                           runtime=runtime)
        assert res["token_ids"] == stock_ids, (
            f"greedy divergence:\nHKV : {res['token_ids']}\nstock: {stock_ids}"
        )
        # the final generated token is never forwarded, so the KV cache holds
        # prompt + N - 1 tokens (same semantics as stock generate)
        assert runtime.cache.get_seq_length() == 64 + len(res["token_ids"]) - 1
    finally:
        detach_hf_gqa(model)


def test_generate_hkv_chunked_prefill_equivalence():
    """prefill_chunk=16 == prefill_chunk=512 for greedy output."""
    model = build_tiny_llama(seed=5)
    ids = make_ids(120, seed=11)

    outs = []
    for chunk in (16, 512):
        runtime = attach_hf_gqa(
            model, cfg=HorizonGQAConfig(n_sink=4, hot_window=32, block_size=16,
                                        top_blocks_per_head=None)
        )
        try:
            class _Tok:
                eos_token_id = None
                def decode(self, toks, skip_special_tokens=True):
                    return ""

            res = generate_hkv(model, _Tok(), input_ids=ids, max_new_tokens=16,
                               temperature=0.0, do_sample=False, eos_token_id=None,
                               runtime=runtime, prefill_chunk=chunk)
            outs.append(res["token_ids"])
        finally:
            detach_hf_gqa(model)
            runtime.close()
    assert outs[0] == outs[1]


def test_model_generate_with_facade_cache():
    """The NullCache facade also drives stock ``model.generate`` directly."""
    model = build_tiny_llama(seed=9)
    ids = make_ids(48, seed=13)
    with torch.inference_mode():
        stock = model.generate(ids, max_new_tokens=12, do_sample=False,
                               pad_token_id=0, eos_token_id=None)
    stock_ids = stock[0, ids.shape[1]:].tolist()

    runtime = attach_hf_gqa(
        model, cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                                    top_blocks_per_head=None)
    )
    try:
        with torch.inference_mode():
            got = model.generate(
                ids, max_new_tokens=12, do_sample=False, pad_token_id=0,
                eos_token_id=None, past_key_values=runtime.cache,
            )
        got_ids = got[0, ids.shape[1]:].tolist()
        assert got_ids == stock_ids, f"{got_ids} != {stock_ids}"
    finally:
        detach_hf_gqa(model)
        runtime.close()
