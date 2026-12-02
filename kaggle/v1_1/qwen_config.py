"""Config-driven Qwen3.5/3.8 text model descriptor (v1.1).

Parses either a VL-wrapped config (top-level ``text_config``) or a flat text
config, from a JSON path or an already-parsed dict. All geometry used by the
v1.1 engine is sourced from here; no 27B constants live in the core modules.

RoPE fields are accepted from ``rope_parameters`` (transformers >= 5.x) or the
older top-level keys. ``tie_word_embeddings`` is read from the top level first
(VL wrapper), then from the text sub-config.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def _as_layer_types(text: Mapping[str, Any]) -> tuple[str, ...]:
    n = int(text["num_hidden_layers"])
    explicit = text.get("layer_types")
    interval = int(text.get("full_attention_interval", 4))
    derived = tuple(
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(n))
    if explicit is None:
        return derived
    explicit = tuple(explicit)
    if len(explicit) != n:
        raise ValueError(
            f"layer_types has {len(explicit)} entries, expected {n}")
    bad = set(explicit) - {"linear_attention", "full_attention",
                           "sliding_attention"}
    if bad:
        raise ValueError(f"unsupported layer types: {sorted(bad)}")
    full = tuple(t == "full_attention" for t in explicit)
    if any(t == "sliding_attention" for t in explicit):
        raise ValueError("sliding_attention layers are not supported")
    if full != tuple(t == "full_attention" for t in derived):
        raise ValueError(
            "layer_types disagree with full_attention_interval "
            f"({explicit!r} vs interval {interval})")
    return explicit


@dataclass(frozen=True)
class QwenTextConfig:
    model_id: Optional[str]
    revision: Optional[str]
    architectures: tuple[str, ...]
    model_type: str
    is_vl_wrapper: bool
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    full_attention_interval: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    attention_bias: bool
    attn_output_gate: bool
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...] = field(default_factory=tuple)

    @property
    def num_full_layers(self) -> int:
        return sum(t == "full_attention" for t in self.layer_types)

    @property
    def num_linear_layers(self) -> int:
        return sum(t == "linear_attention" for t in self.layer_types)

    def full_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types)
                     if t == "full_attention")

    def expected_text_tensor_count(self) -> int:
        """Stored layer tensors plus embed/final norm and optional lm_head."""
        top_level = 2 if self.tie_word_embeddings else 3
        return 14 * self.num_linear_layers + 11 * self.num_full_layers + top_level

    def tp_sharding_plan(self, tp: int = 8) -> dict:
        def div(name: str, value: int) -> dict:
            return {"name": name, "value": value, "tp": tp,
                    "per_device": value // tp if value % tp == 0 else None,
                    "divisible": value % tp == 0}
        plan = {k: div(k, v) for k, v in {
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
        }.items()}
        plan["needs_kv_replication"] = self.num_key_value_heads % tp != 0
        plan["needs_head_padding"] = (
            self.num_attention_heads % tp != 0
            or self.linear_num_key_heads % tp != 0
            or self.linear_num_value_heads % tp != 0)
        return plan

    def validate(self) -> "QwenTextConfig":
        if self.num_hidden_layers != len(self.layer_types):
            raise ValueError("layer_types length mismatch")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of KV heads")
        if self.head_dim <= 0 or self.rotary_dim <= 0:
            raise ValueError("head_dim/rotary_dim must be positive")
        if self.rotary_dim % 2 != 0 or self.rotary_dim > self.head_dim:
            raise ValueError("rotary_dim must be even and <= head_dim")
        if self.linear_conv_kernel_dim <= 0:
            raise ValueError("linear_conv_kernel_dim must be positive")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("rms_norm_eps and rope_theta must be positive")
        return self


def resolve_eos_token_ids(config_dict: Mapping[str, Any],
                          generation_config_dict: Optional[Mapping[str, Any]] = None,
                          tokenizer: Any = None) -> tuple[int, ...]:
    """EOS ids with a graceful fallback chain.

    ``generation_config.json`` is absent for Qwen3.5-9B (HTTP 404), so the
    text config and tokenizer are valid sources.
    """
    def norm(value) -> list[int]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [int(v) for v in value if v is not None]
        return [int(value)]

    text = config_dict.get("text_config", config_dict)
    for source in (generation_config_dict,
                   text, config_dict):
        if not source:
            continue
        ids = norm(source.get("eos_token_id"))
        if ids:
            return tuple(sorted(set(ids)))
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        return (int(tokenizer.eos_token_id),)
    raise ValueError("no EOS token id found in generation config, model config, "
                     "or tokenizer")


def load_text_config(source, *, model_id: Optional[str] = None,
                     revision: Optional[str] = None,
                     generation_config: Optional[Mapping[str, Any]] = None,
                     tokenizer: Any = None) -> QwenTextConfig:
    if isinstance(source, Mapping):
        raw = dict(source)
    else:
        raw = json.loads(Path(source).read_text(encoding="utf8"))

    is_vl = isinstance(raw.get("text_config"), Mapping)
    text = raw["text_config"] if is_vl else raw
    if "num_hidden_layers" not in text:
        raise ValueError("not a Qwen3.5/3.8 text config: num_hidden_layers missing")

    rope = text.get("rope_parameters") or {}
    partial = rope.get("partial_rotary_factor",
                       text.get("partial_rotary_factor", 1.0))
    theta = rope.get("rope_theta", text.get("rope_theta", 10000.0))
    head_dim = int(text.get("head_dim")
                   or text["hidden_size"] // text["num_attention_heads"])
    tie = raw.get("tie_word_embeddings",
                  text.get("tie_word_embeddings", False))

    cfg = QwenTextConfig(
        model_id=model_id or raw.get("_name_or_path"),
        revision=revision,
        architectures=tuple(raw.get("architectures") or ()),
        model_type=str(text.get("model_type", raw.get("model_type", ""))),
        is_vl_wrapper=is_vl,
        num_hidden_layers=int(text["num_hidden_layers"]),
        layer_types=_as_layer_types(text),
        full_attention_interval=int(text.get("full_attention_interval", 4)),
        hidden_size=int(text["hidden_size"]),
        intermediate_size=int(text["intermediate_size"]),
        vocab_size=int(text["vocab_size"]),
        max_position_embeddings=int(text.get("max_position_embeddings", 0)),
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        num_attention_heads=int(text["num_attention_heads"]),
        num_key_value_heads=int(text["num_key_value_heads"]),
        head_dim=head_dim,
        rotary_dim=int(head_dim * float(partial)),
        rope_theta=float(theta),
        attention_bias=bool(text.get("attention_bias", False)),
        attn_output_gate=bool(text.get("attn_output_gate", True)),
        linear_num_key_heads=int(text["linear_num_key_heads"]),
        linear_num_value_heads=int(text["linear_num_value_heads"]),
        linear_key_head_dim=int(text["linear_key_head_dim"]),
        linear_value_head_dim=int(text["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(text["linear_conv_kernel_dim"]),
        tie_word_embeddings=bool(tie),
        eos_token_ids=resolve_eos_token_ids(
            raw, generation_config, tokenizer),
    )
    return cfg.validate()
