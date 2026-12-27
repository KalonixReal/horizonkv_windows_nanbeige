"""Nanbeige4.3 looped-transformer tests (tiny 2-layer x 2-loop random model).

Uses the real ``modeling_nanbeige.py`` (Apache-2.0, bundled in
``tests/nanbeige_tiny/``) with a shrunken config so everything runs on CPU
with no download.  This is the exact architecture of Nanbeige4.3-3B: each
physical layer fires once per loop with
``cache_layer_idx = loop_idx * n_layers + layer_idx``, giving 2x2 = 4
effective KV streams here (22x2 = 44 on the real 3B model).

Asserts:
  * attach creates exactly num_loops * n_layers streams with the right keys,
  * tiered exact-mode logits match stock DynamicCache logits,
  * greedy decode via generate_hkv matches model.generate,
  * long contexts force L4 spill and stay within int8 noise,
  * multi-turn continuation reuses the same streams correctly,
  * the call-counter fallback keys streams identically when a host model
    omits cache_layer_idx.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TINY_DIR = Path(__file__).resolve().parent / "nanbeige_tiny"


def build_tiny_nanbeige(seed: int = 0):
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(str(TINY_DIR), trust_remote_code=True)
    cfg._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model.eval()
    return model


def make_ids(n: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, 30000, (1, n), generator=g)


@pytest.fixture(scope="module")
def model():
    return build_tiny_nanbeige()


class _Tok:
    """Minimal tokenizer shim for generate_hkv (ids in, ids out)."""

    eos_token_id = None

    def decode(self, toks, skip_special_tokens=True):
        return ""


def test_nanbeige_stream_keying(model):
    """2 physical layers x 2 loops -> 4 streams keyed 0..3."""
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa

    ids = make_ids(40)
    runtime = attach_hf_gqa(
        model,
        cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                             top_blocks_per_head=None),
    )
    try:
        assert runtime.num_loops == 2
        assert runtime.num_cache_layers == 4  # 2 wrapped modules x 2 loops
        with torch.inference_mode():
            model(input_ids=ids, past_key_values=runtime.cache, use_cache=True)
        assert sorted(runtime.streams.keys()) == [0, 1, 2, 3], runtime.streams.keys()
        for st in runtime.streams.values():
            assert st._n_sink == 4
            assert st.offset == 40  # every stream saw all 40 tokens
            assert st.n_blocks == 0  # hot ring covers everything
    finally:
        detach_hf_gqa(model)
        runtime.close()


def test_nanbeige_logits_parity(model):
    """Exact-mode tiered logits == stock DynamicCache logits (no spill)."""
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa

    ids = make_ids(120)
    with torch.inference_mode():
        ref = model(input_ids=ids, use_cache=True).logits

    runtime = attach_hf_gqa(
        model,
        cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                             top_blocks_per_head=None),
    )
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 1e-4, f"nanbeige parity err {err}"
    finally:
        detach_hf_gqa(model)
        runtime.close()


def test_nanbeige_logits_parity_with_l4_spill(model):
    """Tiny hot window -> int8 L4 blocks; parity within quantization noise."""
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa

    ids = make_ids(360)
    with torch.inference_mode():
        ref = model(input_ids=ids, use_cache=True).logits

    runtime = attach_hf_gqa(
        model,
        cfg=HorizonGQAConfig(n_sink=4, hot_window=40, block_size=16,
                             top_blocks_per_head=None),
    )
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 0.25, f"nanbeige L4 spill parity err {err}"
        assert all(st.n_blocks > 0 for st in runtime.streams.values())
        assert runtime.cache.get_seq_length() == 360
    finally:
        detach_hf_gqa(model)
        runtime.close()


def test_nanbeige_greedy_generate_parity(model):
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa, generate_hkv

    ids = make_ids(64, seed=5)
    with torch.inference_mode():
        stock = model.generate(ids, max_new_tokens=24, do_sample=False,
                                pad_token_id=0, eos_token_id=None)
    stock_ids = stock[0, ids.shape[1]:].tolist()

    runtime = attach_hf_gqa(
        model,
        cfg=HorizonGQAConfig(n_sink=4, hot_window=256, block_size=16,
                             top_blocks_per_head=None),
    )
    try:
        res = generate_hkv(model, _Tok(), input_ids=ids, max_new_tokens=24,
                           temperature=0.0, do_sample=False, eos_token_id=None,
                           runtime=runtime)
        assert res["token_ids"] == stock_ids, (
            f"nanbeige greedy divergence:\nHKV : {res['token_ids']}\nstock: {stock_ids}"
        )
    finally:
        detach_hf_gqa(model)
        runtime.close()


def test_nanbeige_multi_turn_continuation(model):
    """Second turn appends to the same streams; equals one-shot forward."""
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa

    turn1 = make_ids(80, seed=9)
    turn2 = make_ids(60, seed=10)
    with torch.inference_mode():
        ref = model(input_ids=torch.cat([turn1, turn2], dim=1), use_cache=True).logits[:, -60:, :]

    runtime = attach_hf_gqa(
        model,
        cfg=HorizonGQAConfig(n_sink=4, hot_window=48, block_size=16,
                             top_blocks_per_head=None),
    )
    try:
        with torch.inference_mode():
            model(input_ids=turn1, past_key_values=runtime.cache, use_cache=True)
            out = model(input_ids=turn2, past_key_values=runtime.cache, use_cache=True)
        err = (out.logits - ref).abs().max().item()
        assert err < 0.25, f"multi-turn continuation err {err}"
        assert runtime.cache.get_seq_length() == 140
        for st in runtime.streams.values():
            assert st.offset == 140
    finally:
        detach_hf_gqa(model)
        runtime.close()


def test_call_count_fallback_stream_keying():
    """Without cache_layer_idx, loops key streams via per-module call counters."""
    from horizonkv.torch_gqa import HorizonGQAConfig, attach_hf_gqa, detach_hf_gqa

    class _Rotary:
        def __call__(self, v, pos_ids):
            S = pos_ids.shape[-1]
            d = v.shape[-1]
            cos = torch.ones(1, S, d)
            return cos, torch.zeros(1, S, d)

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 4 * 8)
            self.k_proj = torch.nn.Linear(32, 2 * 8)
            self.v_proj = torch.nn.Linear(32, 2 * 8)
            self.o_proj = torch.nn.Linear(4 * 8, 32)
            self.layer_idx = 1
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.head_dim = 8
            self.rotary_emb = _Rotary()

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _FakeAttn()
            self.config = SimpleNamespace(num_loops=2, loop_loss_weights=[])

        def parameters(self, recurse=True):
            return self.attn.parameters(recurse)

    m = _FakeModel()
    runtime = attach_hf_gqa(
        m, cfg=HorizonGQAConfig(n_sink=2, hot_window=64, block_size=16,
                                top_blocks_per_head=None)
    )
    try:
        assert runtime.num_loops == 2
        assert runtime.num_cache_layers == 2  # 1 module x 2 loops
        hs = torch.randn(1, 6, 32)
        pos = torch.arange(6)
        with torch.inference_mode():
            # loop pass 0 (no cache_layer_idx kwarg -> fallback)
            m.attn(hs, position_ids=pos.unsqueeze(0), use_cache=False)
            # loop pass 1
            m.attn(hs, position_ids=pos.unsqueeze(0), use_cache=False)
        # layer_idx=1: loop0 -> 0*1+1 = 1, loop1 -> 1*1+1 = 2
        assert sorted(runtime.streams.keys()) == [1, 2], runtime.streams.keys()
    finally:
        detach_hf_gqa(m)
        runtime.close()
