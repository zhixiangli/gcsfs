"""Shared LLaMA tensor-parallel plan and dimension-check helpers.

Kept free of top-level ``torch`` imports so non-torch tooling and tests can
import this module directly.
"""

from __future__ import annotations

_TP_DIVISIBLE_DIMS = (
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
)


def validate_llama_tp_dimensions(config, tp_size: int) -> None:
    """Raise ``ValueError`` unless ``tp_size >= 1`` is an ``int`` dividing TP dims.

    Rejects booleans, non-integers, non-positive values, and any ``tp_size``
    that does not evenly divide all TP-sharded dimensions on ``config``.
    """
    if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size <= 0:
        raise ValueError(f"tp_size must be an int >= 1, got {tp_size!r}")
    bad = {
        name: getattr(config, name)
        for name in _TP_DIVISIBLE_DIMS
        if getattr(config, name) % tp_size != 0
    }
    if bad:
        raise ValueError(f"tp_size={tp_size} does not evenly divide {bad}")


def apply_llama_tp(model, tp_mesh) -> None:
    """Apply tensor parallelism to a LLaMA model's embeddings, head, and layers.

    Top-level modules that are absent (e.g. on a pipeline stage) are skipped.
    """
    from torch.distributed.tensor import Replicate
    from torch.distributed.tensor.parallel import (
        ColwiseParallel,
        RowwiseParallel,
        parallelize_module,
    )

    top_level_plan = {
        "model.embed_tokens": RowwiseParallel(
            input_layouts=Replicate(), output_layouts=Replicate()
        ),
        "lm_head": ColwiseParallel(output_layouts=Replicate()),
    }
    present = {name for name, _ in model.named_modules()}
    parallelize_module(
        model,
        tp_mesh,
        {fqn: style for fqn, style in top_level_plan.items() if fqn in present},
    )

    layer_plan = {
        "self_attn.q_proj": ColwiseParallel(),
        "self_attn.k_proj": ColwiseParallel(),
        "self_attn.v_proj": ColwiseParallel(),
        "self_attn.o_proj": RowwiseParallel(),
        "mlp.gate_proj": ColwiseParallel(),
        "mlp.up_proj": ColwiseParallel(),
        "mlp.down_proj": RowwiseParallel(),
    }
    # children() yields the layers of both an nn.ModuleList and a stage's nn.ModuleDict.
    for layer in model.model.layers.children():
        parallelize_module(layer, tp_mesh, layer_plan)
