# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.

from fastapi import FastAPI


def register_instrumentator_api_routers(app: FastAPI):
    from .basic import router as basic_router

    app.include_router(basic_router)

    from .health import router as health_router

    app.include_router(health_router)

    from .metrics import attach_router as metrics_attach_router

    metrics_attach_router(app)

    from .offline_docs import attach_router as offline_docs_attach_router

    offline_docs_attach_router(app)

    # Adds no route without --ui
    from vllm.merlin.chat_page import attach_router as chat_page_attach_router

    chat_page_attach_router(app)
