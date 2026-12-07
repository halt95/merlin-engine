# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One family-name table for the Flash-Next (Qwen4Exp) model family.

Every gate that checks for ``"Qwen4ExpForCausalLM"`` / ``"qwen4_exp"`` reads
this table rather than a literal, so a renamed upstream class is one edit here,
or one env entry with no code change::

    VLLM_FLASHNEXT_FAMILY_ALIASES="Qwen4NextForCausalLM=Qwen4ExpForCausalLM,qwen4_next=qwen4_exp"

The official Qwen 4 names (``Qwen4MoeFor*``, ``Qwen4For*``, ``qwen4_moe*``,
``qwen4``, ``qwen4_text``) are built in (BUILTIN_ALIASES); the env adds more.

Each ``alias=canonical`` entry makes ``alias`` behave exactly like ``canonical``
at every site (model registry, config-class map, RecoverSSM allowlist, PLE
n-gram layer fields, the speculative MTP rewrite, the graph-profile guards and the PLE
pull-transport gate).  Unset, the resolved sets are the historical literals
plus the built-in Qwen 4 names, so Flash-Next behaviour is unchanged. Set the env before importing
vLLM: HF config and model registries install aliases once at startup.

This module is stdlib-only on purpose: it is imported by the config layer, the
model registry and the worker, and must not create import cycles.
"""

import os
from collections.abc import Iterable, Mapping
from typing import TypeVar

ENV_ALIASES = "VLLM_FLASHNEXT_FAMILY_ALIASES"

#: Role -> canonical architecture (class) name.
CANONICAL_ARCH: Mapping[str, str] = {
    "causal_lm": "Qwen4ExpForCausalLM",
    "conditional_generation": "Qwen4ExpForConditionalGeneration",
    "mtp": "Qwen4ExpMTP",
}

#: Architectures that are a target model (not the MTP drafter).
TARGET_ROLES = ("causal_lm", "conditional_generation")
ALL_ROLES = ("causal_lm", "conditional_generation", "mtp")

#: Canonical HF ``model_type`` values of the family (config / text config).
CANONICAL_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text")
#: The model_type the speculative config rewrites to for the native MTP head.
MTP_MODEL_TYPE = "qwen4_exp_mtp"
#: model_type -> HF config class name (resolved lazily by transformers_utils).
MODEL_TYPE_CONFIG_CLASS: Mapping[str, str] = {
    "qwen4_exp": "Qwen4ExpConfig",
    "qwen4_exp_text": "Qwen4ExpTextConfig",
}

#: Built-in members: the official Qwen 4 names (transformers PR 51678, ``qwen4`` /
#: ``qwen4_moe``). Their modeling is Qwen4Exp (dense Qwen 4 swaps the MoE block
#: for a dense MLP and drops PLE), so they join every family gate like an env
#: alias, with no env. Their HF config classes are their own
#: (vllm/transformers_utils/configs/qwen4.py, keyed by model_type in
#: ``_CONFIG_REGISTRY``), not the Qwen4Exp ones: transformers changed defaults
#: (the QSA indexer is on unless the checkpoint says otherwise), so these are
#: not config-class aliases and ``expand_model_types`` leaves them out.
BUILTIN_ALIASES: Mapping[str, str] = {
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4ForCausalLM": "Qwen4ExpForCausalLM",
    "Qwen4ForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4": "qwen4_exp",
    "qwen4_text": "qwen4_exp_text",
}
#: The dense members of BUILTIN_ALIASES (launcher notes, tests).
BUILTIN_DENSE = frozenset(
    {"Qwen4ForCausalLM", "Qwen4ForConditionalGeneration", "qwen4", "qwen4_text"}
)

_V = TypeVar("_V")


def _parse(raw: str) -> dict[str, str]:
    aliases: dict[str, str] = {}
    known = set(CANONICAL_ARCH.values()) | set(CANONICAL_MODEL_TYPES)
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        alias, sep, canonical = (part.strip() for part in item.partition("="))
        if not sep or not alias or not canonical:
            raise ValueError(
                f"{ENV_ALIASES} entries must be alias=canonical, got {item!r}"
            )
        if canonical not in known:
            raise ValueError(
                f"{ENV_ALIASES}: {canonical!r} is not a Flash-Next family name; "
                f"expected one of {sorted(known)}"
            )
        if alias in known:
            raise ValueError(
                f"{ENV_ALIASES}: alias {alias!r} is already a canonical name"
            )
        if alias in BUILTIN_ALIASES:
            # Day-one recipes exported e.g. qwen4=qwen4_exp; the name is built in
            # now, so the same mapping is a no-op and a different one is refused.
            if BUILTIN_ALIASES[alias] != canonical:
                raise ValueError(
                    f"{ENV_ALIASES}: {alias!r} is a built-in Flash-Next family "
                    f"name for {BUILTIN_ALIASES[alias]!r}, not {canonical!r}"
                )
            continue
        aliases[alias] = canonical
    return aliases


_cache: tuple[str, dict[str, str]] | None = None


def aliases() -> dict[str, str]:
    """alias -> canonical name, parsed from the env (empty when unset).

    The built-in names (BUILTIN_ALIASES) are not in it; ``members()`` has both."""
    global _cache
    raw = os.environ.get(ENV_ALIASES, "")
    if _cache is None or _cache[0] != raw:
        _cache = (raw, _parse(raw))
    return dict(_cache[1])


def members() -> dict[str, str]:
    """Every non-canonical family name -> its canonical name: built-in, then env."""
    return {**BUILTIN_ALIASES, **aliases()}


def archs(roles: Iterable[str] = ALL_ROLES) -> tuple[str, ...]:
    """Canonical, built-in and env-aliased architecture names for the roles."""
    canon = [CANONICAL_ARCH[role] for role in roles]
    extra = [a for a, c in members().items() if c in canon]
    return (*canon, *extra)


def target_archs() -> tuple[str, ...]:
    return archs(TARGET_ROLES)


def model_types() -> frozenset[str]:
    """Canonical, built-in and env-aliased target model_type values."""
    extra = {a for a, c in members().items() if c in CANONICAL_MODEL_TYPES}
    return frozenset((*CANONICAL_MODEL_TYPES, *extra))


def is_official_qwen4_model_type(model_type: str) -> bool:
    """Whether ``model_type`` is an official Qwen 4 (``qwen4``, ``qwen4_moe``,
    ...): a ``qwen4`` name outside the canonical Flash-Next family."""
    return model_type.startswith("qwen4") and not model_type.startswith(
        CANONICAL_MODEL_TYPES[0]
    )


def expand_by_role(values: Mapping[str, _V]) -> dict[str, _V]:
    """{role: value} -> {arch name: value} for the canonical, built-in and
    aliased names."""
    out: dict[str, _V] = {}
    for role, value in values.items():
        for name in archs((role,)):
            out[name] = value
    return out


def expand_model_types(values: Mapping[str, _V]) -> dict[str, _V]:
    """{canonical model_type: value} -> also keyed by its env aliases (the
    built-in Qwen 4 model types have config classes of their own)."""
    out: dict[str, _V] = dict(values)
    for alias, canonical in aliases().items():
        if canonical in values:
            out[alias] = values[canonical]
    return out


#: The two spellings of the MTP module count a Flash-Next family text config may
#: carry (Qwen4Exp's own field first, then the DeepSeek-style one).
MTP_COUNT_FIELDS = ("mtp_num_hidden_layers", "num_nextn_predict_layers")


def mtp_layer_count(text_config: object) -> int | None:
    """The checkpoint's declared MTP module count, one reading shared by the
    speculative rewrite (``n_predict``) and the drafter (``num_mtp_layers``).

    ``None`` when neither field is set; a negative or non-integer value, or the
    two fields disagreeing, is refused. qwen4-day1"""
    declared = {}
    for name in MTP_COUNT_FIELDS:
        value = getattr(text_config, name, None)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name}={value!r}: an MTP module count is a whole number >= 0")
        declared[name] = value
    if len(set(declared.values())) > 1:
        raise ValueError(f"conflicting MTP module counts: {declared}")
    return next(iter(declared.values()), None)
