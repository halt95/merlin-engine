# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One profile list per model family: a variant's rows are its base's rows plus the changes the variant lists.

A fine-tune with its base's shapes (Swift 1.5, the abliterated and ThinkingCap packs) runs on the same cards, layouts,
KV pins and settings. A registry file writes those rows once, under the base checkpoint, and names each variant in its
``variants`` block:

    "variants": {
     "swift1.5": {
      "base": "flash-next",                        the checkpoint whose rows it takes
      "ids": ["fn-", "fn-swift1.5-"],              base id prefix, variant id prefix
      "test_status": "own",                        "own": untested unless a row says otherwise; "inherit": the base's
      "all": {"notes": {"prepend": ["..."]}},      changes to every row
      "rows": {                                    changes to one row, by the part of the id after the prefix
       "quad-3090": {"serve.max_num_seqs": {"value": 12, "why": "measured on this checkpoint"}}
      },
      "omit": {"octo-3090-tp2pp4": "why this setup is not offered"}
     }
    }

A change names a dotted field and one or more of ``value``, ``like`` (another base row, by its key: take that row's value and
keep following it), ``unset`` (true), ``prefix`` / ``suffix`` / ``replace`` (text) and ``prepend`` / ``append`` (lists). ``{base_id}`` and ``{id}`` in its text become the two row ids. To switch something on or
off for one variant only, add a change to its ``rows`` (or ``all``). A change to a setting must say ``why``; everything is a
setting but titles, notes, evidence and the row's own test status (a status inside ``serve`` switches a mode on, so it is one).
Change one field, not the object around it, so the variant keeps following its base's other fields. A change that has no
effect, or that names an unknown row or field, is refused, so the list is always the full and current difference.

With ``"test_status": "own"`` the base's test results are dropped, and ``all`` must give the variant's own ``evidence``,
``notes`` and, where the base rows have one, ``acceptance``: a run of the base is never shown as the variant's.

``registry.load_registry`` returns the expanded rows, so every reader sees ordinary rows with their usual ids. A family whose
variants serve the same row ids (``"ids": null``, the 27B) keeps one set of rows; ``for_checkpoint`` gives the registry as one
checkpoint serves it, with that variant's changes.

``tested_packs`` ties test results to files: for each checkpoint with tested rows, the checksum list of the pack that was
tested and the ``pack_id`` of its weights and KV scales; for a variant with its own test status, also the ``settings_id`` of
each row it was tested with. When a pack is replaced, or a tested row's settings change (its own, or its base's),
tests/merlin_cpu/test_profile_variants.py fails until the rows are tested again (record the new id) or marked untested.

    python tools/merlin/profile_variants.py        print every variant's differences from its base, and the pack ids

Standard library only, no GPU needed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_MISSING = object()
_TEXT_OPS = ("prefix", "suffix", "replace")
_LIST_OPS = ("prepend", "append")
_OPS = ("value", "like", "unset", *_TEXT_OPS, *_LIST_OPS)
_KEYS = {"base", "ids", "test_status", "all", "rows", "omit"}
# What describes a row rather than configures it. Every other field is a setting: a change to it needs a reason.
_ABOUT = ("title", "notes", "evidence", "acceptance", "status", "tested_label", "recipe_launcher", "capacity.estimate",
          "match.tested_gpu_names", "match.testing_gpu_names", "match.status_p2p_modes")
_FIXED = ("id", "checkpoint")
_OPTIONAL = {"blocked", "named_only", "auto_select", "tested_label", "serve.vision"}  # fields a row may have though no row of the file does


class VariantError(ValueError):
    """A ``variants`` block is malformed or out of date with its base rows."""


def is_setting(path: str) -> bool:
    """True when ``path`` configures the server (a change needs a ``why``), False for text and test status."""
    return path not in _ABOUT and path.rsplit(".", 1)[-1] != "basis"


def _get(row: dict[str, Any], path: str) -> Any:
    for key in path.split("."):
        if not isinstance(row, dict) or key not in row:
            return _MISSING
        row = row[key]
    return row


def _put(row: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for key in parents:
        row = row.setdefault(key, {})
        if not isinstance(row, dict):
            raise VariantError(f"{path}: {key} is not an object")
    if value is _MISSING:
        row.pop(last, None)
    else:
        row[last] = value


def _fill(value: Any, ids: dict[str, str]) -> Any:
    if isinstance(value, str):
        for key, pid in ids.items():
            value = value.replace("{" + key + "}", pid)
        return value
    if isinstance(value, list):
        return [_fill(v, ids) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, ids) for k, v in value.items()}
    return value


def _changed(old: Any, change: dict[str, Any], ids: dict[str, str], where: str) -> Any:
    if change.get("unset"):
        return _MISSING
    new = copy.deepcopy(change["value"]) if "value" in change else old
    new = _fill(new, ids) if "value" in change else new
    if any(op in change for op in _TEXT_OPS):
        if not isinstance(new, str):
            raise VariantError(f"{where}: prefix, suffix and replace are for text")
        if "replace" in change:
            find, put = change["replace"]
            if find not in new:
                raise VariantError(f"{where}: {find!r} is not in the base text")
            new = new.replace(find, _fill(put, ids), 1)
        new = _fill(change.get("prefix", ""), ids) + new + _fill(change.get("suffix", ""), ids)
    if any(op in change for op in _LIST_OPS):
        if not isinstance(new, list):
            raise VariantError(f"{where}: prepend and append are for lists")
        new = _fill(change.get("prepend", []), ids) + new + _fill(change.get("append", []), ids)
    return new


def _check_change(path: str, change: Any, where: str) -> None:
    if not isinstance(change, dict) or not any(op in change for op in _OPS):
        raise VariantError(f"{where}: a change needs one of {', '.join(_OPS)}")
    unknown = sorted(set(change) - {*_OPS, "why"})
    if unknown:
        raise VariantError(f"{where}: unknown {', '.join(unknown)}")
    if "value" in change and "like" in change:
        raise VariantError(f"{where}: give value or like, not both")
    if "unset" in change and (change["unset"] is not True or set(change) - {"unset", "why"}):
        raise VariantError(f"{where}: unset is true and stands alone")
    if "replace" in change and not (isinstance(change["replace"], list) and len(change["replace"]) == 2):
        raise VariantError(f"{where}: replace is [old, new]")
    if any(op in change and not isinstance(change[op], list) for op in _LIST_OPS):
        raise VariantError(f"{where}: prepend and append take lists")
    if path in _FIXED:
        raise VariantError(f"{where}: {path} is set by the variant's name and ids")
    if is_setting(path) and not str(change.get("why") or "").strip():
        raise VariantError(f"{where}: a changed setting needs a why")


def _claims(node: Any) -> bool:
    """True when ``node`` holds a status other than untested."""
    if isinstance(node, dict):
        return node.get("status", "untested") != "untested" or any(_claims(v) for v in node.values())
    return isinstance(node, list) and any(_claims(v) for v in node)


def _like(key: Any, path: str, rows: dict[str, Any] | None, where: str) -> Any:
    source = (rows or {}).get(key)
    value = _MISSING if source is None else _get(source, path)
    if value is _MISSING:
        raise VariantError(f"{where}: like {key!r}: no such base row, or it has no {path}")
    value = copy.deepcopy(value)
    _reset(value)  # the other row's runs are not this row's
    return value


def _apply(row: dict[str, Any], changes: dict[str, Any], ids: dict[str, str], where: str, every_row: bool,
           like: dict[str, Any] | None = None) -> set[str]:
    """Apply ``changes`` in place; the paths that took effect. A text or list change to a field this row does not have
    is skipped when it is meant for every row."""
    hit = set()
    for path, change in changes.items():
        at = f"{where}: {path}"
        _check_change(path, change, at)
        old = _get(row, path)
        if "like" in change:
            change = {**change, "value": _like(change["like"], path, like, at)}
        if old is _MISSING and "value" not in change:
            if every_row:
                continue
            raise VariantError(f"{at}: the base row has no such field")
        new = _changed(old, change, ids, at)
        if old not in (_MISSING, None) and new not in (_MISSING, None) and type(new) is not type(old):
            raise VariantError(f"{at}: {json.dumps(new, ensure_ascii=False)[:40]} is not a {type(old).__name__} like the base's")
        if isinstance(new, dict) and path not in ("match", "capacity") and "like" not in change and _claims(new):
            raise VariantError(f"{at}: name a status field itself to mark it tested, not the object around it")
        if type(new) is type(old) and new == old:
            if every_row:
                continue
            raise VariantError(f"{at}: the change has no effect; remove it")
        _put(row, path, new)
        hit.add(path)
    return hit


def _reset(node: Any) -> None:
    """Every status inside ``node`` back to untested."""
    if isinstance(node, dict):
        if node.get("status") in ("tested", "testing"):
            node["status"] = "untested"
        for value in node.values():
            _reset(value)
    elif isinstance(node, list):
        for value in node:
            _reset(value)


def _untested(row: dict[str, Any]) -> None:
    """Drop the base's test results: its runs do not cover another checkpoint's weights."""
    row["status"] = "untested"
    row.pop("tested_label", None)
    row.pop("recipe_launcher", None)  # the base recipe's own script
    for key in ("tested_gpu_names", "testing_gpu_names", "status_p2p_modes"):
        row.get("match", {}).pop(key, None)
    if "estimate" in row.get("capacity", {}):
        row["capacity"]["estimate"] = True

    _reset(row.get("serve"))


def _check_variant(name: str, spec: Any, checkpoints: set[str]) -> None:
    if not isinstance(spec, dict) or not {"base", "ids", "test_status"} <= set(spec) or set(spec) - _KEYS:
        raise VariantError(f"variant {name}: needs base, ids and test_status, and may have all, rows and omit")
    if spec["base"] not in checkpoints or name not in checkpoints or spec["base"] == name:
        raise VariantError(f"variant {name}: {name} and its base {spec['base']!r} must both be checkpoints of this file")
    if spec["test_status"] not in ("own", "inherit"):
        raise VariantError(f"variant {name}: test_status is own or inherit")
    ids = spec["ids"]
    if ids is not None and not (isinstance(ids, list) and len(ids) == 2 and all(ids) and ids[0] != ids[1]):
        raise VariantError(f"variant {name}: ids is [base prefix, variant prefix], or null when the row ids are shared")
    for key, why in (spec.get("omit") or {}).items():
        if not str(why).strip():
            raise VariantError(f"variant {name}: omit {key} needs a reason")
    both = sorted(set(spec.get("omit") or {}) & set(spec.get("rows") or {}))
    if both:
        raise VariantError(f"variant {name}: {', '.join(both)} is both changed and omitted")


def _paths(node: Any, at: str = "") -> set[str]:
    out = {at} if at else set()
    if isinstance(node, dict):
        for k, v in node.items():
            out |= _paths(v, f"{at}.{k}" if at else k)
    return out


def _derive(name: str, spec: dict[str, Any], base: dict[str, Any], key: str, used: set[str],
            like: dict[str, Any]) -> dict[str, Any]:
    row = copy.deepcopy(base)
    pid = spec["ids"][1] + key if spec["ids"] else base["id"]
    ids = {"base_id": base["id"], "id": pid}
    if spec["ids"]:
        row["id"] = pid
        row["checkpoint"] = name
    if spec["test_status"] == "own":
        _untested(row)
    used |= _apply(row, spec.get("all") or {}, ids, f"variant {name}, all rows", every_row=True, like=like)
    own = (spec.get("rows") or {}).get(key)
    if own is not None:
        _apply(row, own, ids, f"variant {name}, row {key}", every_row=False, like=like)
    return row


def _checkpoints(reg: dict[str, Any]) -> set[str]:
    return {reg.get("model", ""), *reg.get("checkpoints", {}), *reg.get("launch", {}).get("checkpoints", {})}


def rows_of(reg: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Variant ``name``'s rows, derived from its base's rows in ``reg``."""
    spec = reg["variants"][name]
    _check_variant(name, spec, _checkpoints(reg))
    if spec["base"] in reg["variants"]:
        raise VariantError(f"variant {name}: its base {spec['base']} is itself a variant; name the checkpoint with the rows")
    known = _OPTIONAL.union(*(_paths(p) for p in reg["profiles"]))
    named = {p for ch in [spec.get("all") or {}, *(spec.get("rows") or {}).values()] for p in ch}
    if named - known:
        raise VariantError(f"variant {name}: no row has a field {', '.join(sorted(named - known))}")
    prefix = spec["ids"][0] if spec["ids"] else ""
    default = reg["model"] if spec["ids"] else None
    base = [p for p in reg["profiles"] if not spec["ids"] or (p.get("checkpoint") or default) == spec["base"]]
    stray = [p["id"] for p in base if not p["id"].startswith(prefix)]
    if stray:
        raise VariantError(f"variant {name}: base rows without the id prefix {prefix!r}: {', '.join(stray)}")
    by_key = {p["id"][len(prefix):]: p for p in base}
    unknown = sorted((set(spec.get("rows") or {}) | set(spec.get("omit") or {})) - set(by_key))
    if unknown:
        raise VariantError(f"variant {name}: no {spec['base']} row for {', '.join(unknown)}")
    if spec["test_status"] == "own":
        for field in ("evidence", "notes", "acceptance"):
            if any(field in p for p in base) and "value" not in (spec.get("all") or {}).get(field, {}):
                raise VariantError(f"variant {name}: test_status own needs its own {field} for all rows")
    used: set[str] = set()
    out = [_derive(name, spec, p, key, used, by_key) for key, p in by_key.items() if key not in (spec.get("omit") or {})]
    idle = sorted(set(spec.get("all") or {}) - used)
    if idle:
        raise VariantError(f"variant {name}: changes for all rows with no effect on any: {', '.join(idle)}")
    return out


def expand(reg: dict[str, Any]) -> dict[str, Any]:
    """``reg`` with each variant's rows written out after its base's rows. A variant that shares its base's row ids is
    checked and adds no rows (see ``for_checkpoint``)."""
    variants = reg.get("variants")
    if not variants:
        return reg
    taken = {p.get("checkpoint") for p in reg["profiles"]}
    rows: dict[str, list[dict[str, Any]]] = {}
    for name, spec in variants.items():
        derived = rows_of(reg, name)
        if spec["ids"]:
            if name in taken:
                raise VariantError(f"variant {name}: its rows come from {spec['base']}; do not also list them")
            rows.setdefault(spec["base"], []).extend(derived)
    last = {p.get("checkpoint") or reg["model"]: i for i, p in enumerate(reg["profiles"])}
    out = []
    for i, p in enumerate(reg["profiles"]):
        out.append(p)
        base = p.get("checkpoint") or reg["model"]
        if last[base] == i:
            out.extend(rows.pop(base, []))
    return {**reg, "profiles": out}


def for_checkpoint(reg: dict[str, Any], checkpoint: str | None) -> dict[str, Any]:
    """``reg`` as ``checkpoint`` serves it. Only a variant that shares its base's row ids has a view of its own: its rows,
    with the setups it leaves out under ``omitted``. The view has no ``variants`` left, so taking it twice is harmless."""
    spec = (reg.get("variants") or {}).get(checkpoint)
    if not spec or spec["ids"]:
        return reg
    return {**reg, "profiles": rows_of(reg, checkpoint), "omitted": dict(spec.get("omit") or {}), "variants": {}}


def differences(reg: dict[str, Any], name: str) -> list[str]:
    """One line per setting, test result or setup in which variant ``name`` differs from its base."""
    spec = reg["variants"][name]
    out = [f"{key}: not offered: {why}" for key, why in (spec.get("omit") or {}).items()]
    for key, changes in [("all rows", spec.get("all") or {}), *(spec.get("rows") or {}).items()]:
        for path, change in changes.items():
            if is_setting(path):
                new = "removed" if change.get("unset") else f"as {change['like']}" if "like" in change else json.dumps(change.get("value", "text changed"), ensure_ascii=False)
                out.append(f"{key}: {path} = {new[:120]}: {change['why']}")
            elif path == "status" and "value" in change:
                out.append(f"{key}: test status {change['value']}")
    return out


def pack_id(checksums: str) -> str:
    """A short id of a pack's weights and FP8 KV scales, from the text of its checksum list. Other files (model card,
    chat template, licences) do not change what a row's test results say about speed, memory or quality."""
    rows = []
    for line in checksums.splitlines():
        digest, _, name = line.strip().partition(" ")
        name = name.lstrip(" *")
        if name.endswith(".safetensors") or ("scales" in name and name.endswith(".json")):
            rows.append(f"{digest}  {name}")
    if not rows:
        raise VariantError("the checksum list names no weights")
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()[:16]


def settings(row: dict[str, Any]) -> dict[str, Any]:
    """Every setting of ``row`` by its dotted path: what can differ between two rows besides text and test status."""
    out: dict[str, Any] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict) and node:
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)
        elif path not in _FIXED and is_setting(path) and not path.startswith("serve.kv_alt."):
            out[path] = node

    walk(row, "")
    return out


def settings_id(row: dict[str, Any]) -> str:
    """A short id of the settings a row was tested with (its optional KV type has its own, untested, status)."""
    return hashlib.sha256(json.dumps(settings(row), sort_keys=True).encode()).hexdigest()[:16]


def main() -> int:
    for path in sorted((HERE / "profiles").glob("*.json")):
        reg = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(reg, dict):
            continue
        for name, spec in (reg.get("variants") or {}).items():
            rows = rows_of(reg, name)
            print(f"{name}: {len(rows)} rows from {spec['base']}, test status {spec['test_status']}")
            for line in differences(reg, name) or ["no setting differs"]:
                print(f"  {line}")
        for name, pack in (reg.get("tested_packs") or {}).items():
            now = pack_id((HERE.parents[1] / pack["list"]).read_text(encoding="utf-8"))
            print(f"{name}: tested pack {pack['id']}" + ("" if now == pack["id"] else f", but {pack['list']} is now {now}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
