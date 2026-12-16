# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Plain ``vllm serve <qwen4 pack>`` without ``--trust-remote-code``.

A Qwen4 pack's root ``tokenizer_config.json`` names a custom class
(``tokenizer_class: Qwen4Tokenizer``, ``auto_map.AutoTokenizer:
tokenization_qwen4.Qwen4Tokenizer``) that only loads as remote code, and the
pack ships no ``tokenizer.json`` or class file beside it. The same pack ships
``tokenizer-compat/``: the same BPE vocabulary as a stock HF fast tokenizer plus
the Jinja chat template, which is what every Merlin launcher profile already
serves (``--tokenizer <pack>/tokenizer-compat``). This module finds that
directory so the tokenizer resolution can use it when the operator did not ask
for remote code, with no edit to the pack. ``--trust-remote-code`` keeps
loading the custom class.

The redirect is narrow: only a LOCAL directory the operator named (never a Hub
or ModelScope id, which the registry resolves to a snapshot path before this
runs), whose ``config.json`` is a Qwen4 family, whose root
``tokenizer_config.json`` has the exact custom signature (``tokenizer_class``
Qwen4Tokenizer and ``auto_map.AutoTokenizer[0]`` tokenization_qwen4.Qwen4Tokenizer),
and whose root does NOT load as a stock tokenizer: the root load is attempted
first and kept when it succeeds (file presence proves nothing, the loader's
remote-code gate decides).
"""

from __future__ import annotations

import json
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

COMPAT_DIR = "tokenizer-compat"
#: The custom tokenizer class module the pack's auto_map points at.
CUSTOM_MODULE = "tokenization_qwen4"
CUSTOM_CLASS = "Qwen4Tokenizer"
#: What the compat directory must hold to be a usable HF tokenizer.
_COMPAT_FILES = ("tokenizer_config.json", "tokenizer.json")


def _read_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def names_custom_qwen4_tokenizer(config: dict) -> bool:
    """True only for the exact custom signature of the shipped pack: the class
    name and the first ``auto_map.AutoTokenizer`` entry, both Qwen4's. An
    optional or foreign AutoTokenizer entry in the same module does not match."""
    if config.get("tokenizer_class") != CUSTOM_CLASS:
        return False
    auto_map = config.get("auto_map")
    if not isinstance(auto_map, dict):
        return False
    entry = auto_map.get("AutoTokenizer")
    ref = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
    return ref == f"{CUSTOM_MODULE}.{CUSTOM_CLASS}"


def is_qwen4_family(config: dict) -> bool:
    """A model ``config.json`` of the Qwen4 family (model_type qwen4*, or a
    Qwen4* architecture)."""
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.startswith("qwen4"):
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        isinstance(a, str) and a.startswith("Qwen4") for a in architectures
    )


#: The tail of the one error Transformers raises when a repo's tokenizer needs
#: remote code and the caller did not opt in (``resolve_trust_remote_code`` in
#: ``transformers.dynamic_module_utils``, a ValueError; the same text in every
#: 4.x and 5.x release, whichever repository/message prefix it is given).
_REMOTE_CODE_REFUSAL = "`trust_remote_code=True` to allow custom code to be run"


def is_remote_code_refusal(exc: BaseException) -> bool:
    """Whether `exc` is Transformers' refusal to load custom code without
    ``trust_remote_code``: a ValueError carrying the helper's closing sentence."""
    return isinstance(exc, ValueError) and _REMOTE_CODE_REFUSAL in str(exc)


def root_tokenizer_loads(root: Path) -> tuple[bool, str]:
    """Whether the pack root loads as a tokenizer without remote code, and the
    reason when it does not. The same call plain serve would make.

    Only the remote-code refusal means "does not load": every other exception
    (malformed ``auto_map`` metadata, I/O errors, a corrupt file) propagates, so
    the real problem is reported instead of being papered over by the compat
    directory."""
    from transformers import AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(
            str(root), trust_remote_code=False, local_files_only=True
        )
    except ValueError as exc:
        if not is_remote_code_refusal(exc):
            raise
        text = str(exc).strip().splitlines()
        return False, f"{type(exc).__name__}: {text[0] if text else ''}"[:300]
    return True, ""


def compat_tokenizer_dir(path: str | Path) -> str | None:
    """The pack's ``tokenizer-compat/`` when ``path`` is a local Qwen4 pack whose
    own tokenizer needs remote code and that ships the compat tokenizer; else None.

    All of: a directory; a Qwen4 family ``config.json``; the exact custom
    signature in the root ``tokenizer_config.json``; a complete
    ``tokenizer-compat/``; and a root that does not load as a tokenizer without
    remote code (tried first: a root that loads is kept). Every other tokenizer
    resolves exactly as before.
    """
    try:
        root = Path(path)
        if not root.is_dir():
            return None
    except (OSError, ValueError):
        return None
    model_config = _read_json(root / "config.json")
    if model_config is None or not is_qwen4_family(model_config):
        return None
    config = _read_json(root / "tokenizer_config.json")
    if config is None or not names_custom_qwen4_tokenizer(config):
        return None
    compat = root / COMPAT_DIR
    if not all((compat / name).is_file() for name in _COMPAT_FILES):
        return None
    loads, why = root_tokenizer_loads(root)
    if loads:
        return None
    logger.info_once(
        "Qwen4 pack %s: the root tokenizer does not load without "
        "--trust-remote-code (%s).",
        root,
        why,
    )
    return str(compat)


def resolve_tokenizer_path(
    requested: str | Path,
    resolved: str | Path | None = None,
    *,
    trust_remote_code: bool,
    explicit_loader_options: bool = False,
) -> str | Path:
    """`resolved` (default `requested`), or the pack's tokenizer-compat/ when
    plain serve would otherwise need ``--trust-remote-code`` for the tokenizer.

    `requested` is the name as the operator gave it, before the registry turned
    a Hub id into a snapshot path: only a local directory named by the operator
    qualifies, never a Hub id. Logged once."""
    if resolved is None:
        resolved = requested
    # An explicit tokenizer_type or subfolder changes what the real load does
    # (the selected class, another directory), which the root probe does not
    # reproduce: leave those loads to the stock resolution.
    if trust_remote_code or explicit_loader_options:
        return resolved
    compat = compat_tokenizer_dir(requested)
    if compat is None:
        return resolved
    logger.info_once(
        "Qwen4 pack tokenizer_config names the custom class %s.%s, which needs "
        "--trust-remote-code. Using the pack's %s/ tokenizer instead (same "
        "vocabulary, stock HF fast tokenizer and Jinja chat template, the one "
        "Merlin's launcher serves). Pass --trust-remote-code to load the custom "
        "class. Tokenizer: %s",
        CUSTOM_MODULE,
        CUSTOM_CLASS,
        COMPAT_DIR,
        compat,
    )
    return compat
