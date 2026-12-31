# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The built-in chat page (`--ui`): six static files and one small JSON next to the API.

Off unless `--ui` is given; then nothing here is registered. The page is a plain client of the OpenAI-compatible API:
the API keeps its key check, which covers the JSON too. The files themselves hold nothing secret, so they are served
without one."""

import pathlib
import re
from typing import Any

from vllm.merlin.envs import read_registered
from vllm.version import __version__

HERE = pathlib.Path(__file__).parent
FILES = {
    "/chat": ("index.html", "text/html; charset=utf-8"),
    "/chat/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/chat/style.css": ("style.css", "text/css; charset=utf-8"),
    "/chat/hat.png": ("hat.png", "image/png"),
    "/chat/night.svg": ("night.svg", "image/svg+xml"),
    "/chat/day.svg": ("day.svg", "image/svg+xml"),
}
HEADERS = {
    # Only our own files and our own API; no inline script, no HTML built from text (trusted types), no frames.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
        "require-trusted-types-for 'script'; trusted-types 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",  # an updated server never runs with an old page
}

# The effort levels a model's template knows, by its config's model type. Any other model with a reasoning parser
# gets "Off" alone, which works through enable_thinking.
EFFORTS = {
    "qwen3_5": ("none", "low", "medium", "xhigh"),  # these two: the packs' own template refuses "high"
    "qwen4_exp": ("none", "low", "medium", "xhigh"),
    "qwen4_moe": ("none", "low", "high", "xhigh"),
    "hy_v4": ("no_think", "high"),
    "hy_v4_flash": ("no_think", "high"),
    "inkling2": ("low", "medium", "high"),  # these four always think
    "inkling2_loop": ("low", "medium", "high"),
    "muse_glimmer": ("low", "medium", "high", "xhigh"),
    "mistral_large5": ("low", "high", "max"),
}
LABELS = {
    "none": "Off",
    "no_think": "Off",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Highest",
    "max": "Highest",
}


def thinking_choices(model_types: list[str], default: str | None) -> list[dict[str, Any]]:
    """The entries of the page's thinking menu: a label and what the request sends for it. The first one that sends
    nothing is the server's own default."""
    efforts = next((EFFORTS[t] for t in model_types if t in EFFORTS), ("none",))
    choices = [] if default in efforts else [{"label": "Standard", "send": {}}]
    for effort in efforts:
        if effort == default:
            choices.append({"label": f"{LABELS[effort]} (standard)", "send": {}})
        elif effort == "no_think":  # Hy4's own word, which the API's reasoning_effort does not take
            choices.append({"label": "Off", "send": {"chat_template_kwargs": {"reasoning_effort": "no_think"}}})
        else:
            choices.append({"label": LABELS[effort], "send": {"reasoning_effort": effort}})
    return choices


def release(version: str) -> str:
    """The Merlin release in a wheel's version (0.35.0+merlin3.0.3.4.<commit>), or nothing for a build without one."""
    found = re.search(r"\+merlin(\d+(?:\.\d+)*)\.[0-9a-f]{10}$", version)
    return found[1] if found else ""


def settings(state: Any) -> dict[str, Any]:
    """What the page cannot read from the API: how many pictures one chat may hold and the thinking levels."""
    client, args = state.engine_client, state.args
    processor = getattr(getattr(client, "renderer", None), "mm_processor", None)
    pictures = processor.info.allowed_mm_limits.get("image", 0) if processor is not None else 0
    thinking = []
    if client is not None and args.structured_outputs_config.reasoning_parser:
        configs = (client.model_config.hf_config, client.model_config.hf_text_config)
        types = [str(getattr(c, "model_type", "")).removesuffix("_text") for c in configs]
        thinking = thinking_choices(types, (args.default_chat_template_kwargs or {}).get("reasoning_effort"))
    # The launcher knows which model it starts; the served name does not say it (Swift 1.5 answers to Flash-Next's).
    return {
        "pictures": pictures,
        "thinking": thinking,
        "name": read_registered("MERLIN_MODEL_TITLE"),
        "engine": release(__version__),
    }


def attach_router(app: Any) -> None:
    """Add the page's routes when `--ui` was given."""
    if not getattr(getattr(app.state, "args", None), "ui", False):
        return
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

    def file_route(name: str, media_type: str):
        async def serve():
            return FileResponse(HERE / name, media_type=media_type, headers=HEADERS)

        return serve

    async def chat_settings():
        return JSONResponse(settings(app.state), headers=HEADERS)

    async def to_the_page():
        return RedirectResponse("chat")  # relative: also right behind a proxy's path prefix

    for route, (name, media_type) in FILES.items():
        app.add_api_route(route, file_route(name, media_type), methods=["GET"], include_in_schema=False)
    app.add_api_route("/chat/settings", chat_settings, methods=["GET"], include_in_schema=False)
    app.add_api_route("/", to_the_page, methods=["GET"], include_in_schema=False)
