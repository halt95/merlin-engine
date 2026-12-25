# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Read-only validation of the pinned Hy4 Flash pack's vision assets."""

import json
from pathlib import Path


def validate_pack(root: Path) -> list[str]:
    """Refuse a pack the image class cannot load; return notes for soft gaps.

    The image class needs ``vision_config`` and the ``vit.*`` weights. A chat
    template without the native image markers still serves text, so it is a
    note, not a refusal.
    """
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not config.get("vision_config"):
        raise ValueError("the Hy4 pack has no vision_config")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if not any(name.startswith("vit.") for name in index.get("weight_map", {})):
            raise ValueError("the Hy4 pack has no vit.* weights")
    notes = []
    template = root / "chat_template.jinja"
    text = template.read_text(encoding="utf-8") if template.is_file() else ""
    if "hy_image" not in text or "image_url" not in text:
        notes.append(
            "note: the pack's chat_template.jinja has no native image markers; "
            "image chat requests need a template that emits them"
        )
    return notes
