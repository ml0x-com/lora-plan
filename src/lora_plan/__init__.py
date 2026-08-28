"""lora_plan -- exact LoRA trainable-parameter counts and fine-tuning VRAM plans.

Dependency-free. Every number is derived from the six fields a Hugging Face
``config.json`` publishes plus the ``LoraConfig`` you intend to pass to PEFT.
Nothing is fetched, nothing is guessed, and every constant is named rather than
buried in a magic number.

Two settings fix the trainable parameter count: the rank ``r`` and the set of
target modules.  ``lora_alpha``, dropout, learning rate and schedule change the
model you get, not the memory the run needs -- so they are not inputs here.

Method write-up, including the byte constants and where they come from:
https://ml0x.com/calculators/lora-hyperparameters.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence

__all__ = [
    "ModelShape",
    "TARGET_MODULES",
    "UnsupportedConfigError",
    "module_shapes",
    "lora_parameters_for_linear",
    "trainable_parameters",
    "adapter_bytes",
    "memory_plan",
    "total_bytes",
    "fits_on_card",
    "human_bytes",
    "GIB",
    "NF4_BITS_PER_PARAM",
    "NF4_DOUBLE_QUANT_BITS_PER_PARAM",
]

__version__ = "0.1.0"

GIB = 1024 ** 3

#: The seven linear projections PEFT targets on a Llama-style decoder block.
TARGET_MODULES: Sequence[str] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

#: NF4 stores 4 bits per weight; double quantisation adds ~0.127 bits per weight
#: for the quantised absmax constants.  Stated, not buried.
NF4_BITS_PER_PARAM = 4.0
NF4_DOUBLE_QUANT_BITS_PER_PARAM = 4.127


class UnsupportedConfigError(ValueError):
    """Raised for a config or a rank this arithmetic does not describe."""


@dataclass(frozen=True)
class ModelShape:
    """The config fields the LoRA parameter count actually needs."""

    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        for name in ("num_hidden_layers", "hidden_size", "intermediate_size",
                     "num_attention_heads", "num_key_value_heads", "head_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise UnsupportedConfigError(
                    "%s must be a positive int, got %r" % (name, value))
        if self.num_attention_heads % self.num_key_value_heads:
            raise UnsupportedConfigError(
                "num_attention_heads (%d) is not a multiple of num_key_value_heads "
                "(%d); that is not a grouped-query layout this arithmetic describes"
                % (self.num_attention_heads, self.num_key_value_heads))

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "ModelShape":
        """Build a shape from a parsed ``config.json``.

        ``head_dim`` is read from the published field when present and derived as
        ``hidden_size // num_attention_heads`` otherwise.  ``num_key_value_heads``
        falls back to ``num_attention_heads`` (multi-head attention).  A config
        missing what the formula needs raises :class:`UnsupportedConfigError`
        rather than being approximated.
        """
        def need(key: str) -> int:
            try:
                return int(config[key])  # type: ignore[arg-type]
            except (KeyError, TypeError, ValueError):
                raise UnsupportedConfigError("config has no usable %s" % key)

        layers = need("num_hidden_layers")
        hidden = need("hidden_size")
        inter = need("intermediate_size")
        heads = need("num_attention_heads")
        kv_raw = config.get("num_key_value_heads", heads)
        kv = int(kv_raw)  # type: ignore[arg-type]

        head_dim = config.get("head_dim")
        if head_dim is None:
            if hidden % heads:
                raise UnsupportedConfigError(
                    "hidden_size (%d) is not divisible by num_attention_heads (%d); "
                    "head_dim is not well defined" % (hidden, heads))
            head_dim = hidden // heads
        return cls(layers, hidden, inter, heads, kv, int(head_dim))  # type: ignore[arg-type]


def module_shapes(shape: ModelShape) -> Dict[str, "tuple[int, int]"]:
    """``{module_name: (in_features, out_features)}`` for one decoder block."""
    h = shape.hidden_size
    q_out = shape.num_attention_heads * shape.head_dim
    kv_out = shape.num_key_value_heads * shape.head_dim
    i = shape.intermediate_size
    return {
        "q_proj": (h, q_out),
        "k_proj": (h, kv_out),
        "v_proj": (h, kv_out),
        "o_proj": (q_out, h),
        "gate_proj": (h, i),
        "up_proj": (h, i),
        "down_proj": (i, h),
    }


def lora_parameters_for_linear(in_features: int, out_features: int, rank: int) -> int:
    """``r * (in + out)`` -- the A and B factor matrices for one linear layer."""
    if rank <= 0:
        raise UnsupportedConfigError("rank must be >= 1, got %r" % (rank,))
    if in_features <= 0 or out_features <= 0:
        raise UnsupportedConfigError("linear dimensions must be positive")
    return rank * (in_features + out_features)


def trainable_parameters(shape: ModelShape, rank: int,
                         target_modules: Optional[Iterable[str]] = None) -> int:
    """Exact LoRA trainable parameter count across every decoder block."""
    names = list(TARGET_MODULES if target_modules is None else target_modules)
    if not names:
        raise UnsupportedConfigError("target_modules is empty; nothing would train")
    shapes = module_shapes(shape)
    unknown = [n for n in names if n not in shapes]
    if unknown:
        raise UnsupportedConfigError(
            "unknown target module(s): %s; known: %s"
            % (", ".join(sorted(unknown)), ", ".join(TARGET_MODULES)))
    per_layer = sum(lora_parameters_for_linear(*shapes[n], rank=rank)
                    for n in dict.fromkeys(names))
    return per_layer * shape.num_hidden_layers


def adapter_bytes(trainable: int, bytes_per_param: float = 2.0) -> float:
    """Size of the saved adapter file (default bf16, 2 bytes per parameter)."""
    if trainable < 0 or bytes_per_param <= 0:
        raise UnsupportedConfigError("trainable >= 0 and bytes_per_param > 0 required")
    return float(trainable) * float(bytes_per_param)


def memory_plan(base_parameters: int, trainable: int, mode: str = "lora16",
                optimizer: str = "adam", activation_bytes: float = 1.0 * GIB,
                double_quant: bool = True) -> Dict[str, float]:
    """Per-term training memory, in bytes.

    modes
      ``lora16``  frozen base at 2 bytes per weight, LoRA factors trained
      ``qlora4``  frozen base quantised to NF4, LoRA factors trained
      ``full``    every weight trained; ``trainable`` is ignored

    optimizers
      ``adam``  m and v, 4 bytes each      ``sgdm``  one momentum buffer
      ``sgd``   no optimizer state

    Terms follow the mixed-precision recipe: fp16 trainable weights, fp16
    gradients, an fp32 master copy, and the optimizer state on top.
    ``activation_bytes`` is a caller-supplied measurement; nothing here can
    know your recomputation setting, so it is an input, not a guess.
    """
    if base_parameters < 0 or trainable < 0:
        raise UnsupportedConfigError("parameter counts must be >= 0")
    if activation_bytes < 0:
        raise UnsupportedConfigError("activation_bytes must be >= 0")
    opt_bytes = {"adam": 8.0, "sgdm": 4.0, "sgd": 0.0}
    if optimizer not in opt_bytes:
        raise UnsupportedConfigError(
            "unknown optimizer %r; known: %s" % (optimizer, ", ".join(sorted(opt_bytes))))

    if mode == "full":
        frozen = 0.0
        trained = float(base_parameters)
    elif mode == "lora16":
        frozen = float(base_parameters) * 2.0
        trained = float(trainable)
    elif mode == "qlora4":
        bits = (NF4_DOUBLE_QUANT_BITS_PER_PARAM if double_quant
                else NF4_BITS_PER_PARAM)
        frozen = float(base_parameters) * bits / 8.0
        trained = float(trainable)
    else:
        raise UnsupportedConfigError(
            "unknown mode %r; known: full, lora16, qlora4" % (mode,))

    return {
        "frozen_base": frozen,
        "trainable_weights_fp16": trained * 2.0,
        "gradients_fp16": trained * 2.0,
        "master_weights_fp32": trained * 4.0,
        "optimizer_state": trained * opt_bytes[optimizer],
        "activations": float(activation_bytes),
    }


def total_bytes(plan: Mapping[str, float]) -> float:
    """Sum of a :func:`memory_plan` mapping."""
    return float(sum(plan.values()))


def fits_on_card(plan: Mapping[str, float], card_bytes: float,
                 reserve_bytes: float = 0.0) -> "tuple[bool, float]":
    """``(fits, spare_or_shortfall_bytes)`` against a card, minus a driver reserve."""
    if card_bytes < 0 or reserve_bytes < 0:
        raise UnsupportedConfigError("card_bytes and reserve_bytes must be >= 0")
    usable = float(card_bytes) - float(reserve_bytes)
    spare = usable - total_bytes(plan)
    return (spare >= 0.0, spare)


_UNITS = ("B", "KiB", "MiB", "GiB", "TiB")


def human_bytes(n: float, digits: int = 2) -> str:
    """Binary-prefix rendering, e.g. ``335544320 -> '320.00 MiB'``."""
    value = float(n)
    sign = "-" if value < 0 else ""
    value = abs(value)
    for unit in _UNITS:
        if value < 1024.0 or unit == _UNITS[-1]:
            return "%s%.*f %s" % (sign, digits, value, unit)
        value /= 1024.0
    raise AssertionError("unreachable")
