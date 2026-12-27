"""HorizonKV: O(1)-VRAM & O(1)-Host-RAM attention with O(T) NVMe Direct-I/O L4 for frozen Transformers, MoEs, and MLAs."""

__version__ = "0.2.1"

__all__: list[str] = ["__version__"]

try:
    from horizonkv.attach import (
        attach,
        cache_stats,
        close_cache,
        detect_architecture,
        load_session,
        save_session,
    )
    from horizonkv.gqa_cache import HorizonGQAAttention, HorizonGQACache
    from horizonkv.mla import (
        HorizonMLAAttention,
        HorizonMLACache,
        load_mla_session,
        mla_absorbed_attention,
        patch_mla_with_horizonkv,
        prefill_mla_layerwise_l4,
        save_mla_session,
    )
    _HAS_MLX = True
    __all__.extend([
        "attach",
        "cache_stats",
        "close_cache",
        "detect_architecture",
        "save_session",
        "load_session",
        "save_mla_session",
        "load_mla_session",
        "prefill_mla_layerwise_l4",
        "HorizonMLACache",
        "HorizonMLAAttention",
        "HorizonGQACache",
        "HorizonGQAAttention",
        "mla_absorbed_attention",
        "patch_mla_with_horizonkv",
    ])
except ImportError:
    _HAS_MLX = False

try:
    from horizonkv.torch_mla import (
        TorchHorizonMLAAttention,
        TorchHorizonMLACache,
        TorchHorizonMLASession,
        is_hf_deepseek_mla,
        torch_mla_absorbed_attention,
        wrap_hf_deepseek_mla,
    )
    _HAS_TORCH_MLA = True
    __all__.extend([
        "TorchHorizonMLACache",
        "TorchHorizonMLASession",
        "TorchHorizonMLAAttention",
        "torch_mla_absorbed_attention",
        "is_hf_deepseek_mla",
        "wrap_hf_deepseek_mla",
    ])
except ImportError:
    _HAS_TORCH_MLA = False

try:
    # Pure-PyTorch GQA tiered backend: Windows / CPU / CUDA friendly.
    from horizonkv.torch_gqa import (
        HorizonGQAConfig,
        HorizonGQARuntime,
        HorizonTorchGQACache,
        TorchGQAStream,
        attach_hf_gqa,
        detach_hf_gqa,
        generate_hkv,
    )
    _HAS_TORCH_GQA = True
    __all__.extend([
        "HorizonGQAConfig",
        "HorizonGQARuntime",
        "HorizonTorchGQACache",
        "TorchGQAStream",
        "attach_hf_gqa",
        "detach_hf_gqa",
        "generate_hkv",
    ])
except ImportError:
    _HAS_TORCH_GQA = False

# Cross-platform I/O helpers are importable everywhere (pure stdlib).
from horizonkv import xio as xio  # noqa: F401

try:
    from horizonkv.vllm_connector import (
        HorizonConnectorMetadata,
        HorizonKVConnector,
        HorizonKVConnectorConfig,
        SessionRegistry,
    )
    _HAS_VLLM_CONNECTOR = True
    __all__.extend([
        "HorizonKVConnector",
        "HorizonKVConnectorConfig",
        "HorizonConnectorMetadata",
        "SessionRegistry",
    ])
except ImportError:
    _HAS_VLLM_CONNECTOR = False

_HAS_TORCH = _HAS_TORCH_MLA or _HAS_TORCH_GQA or _HAS_VLLM_CONNECTOR
