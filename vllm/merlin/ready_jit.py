# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Worker-local, cumulative compile calls after the final warmup boundary."""

import atexit
import logging
import os
from contextvars import ContextVar
from functools import wraps
from threading import RLock

logger = logging.getLogger(__name__)
_audit = None


class ReadyAudit:
    def __init__(self, emit):
        self.emit = emit
        self.triton = self.inductor = self.steps = self.errors = 0
        # -1: the first completed step always reports (the audit's steps>0 record).
        self._last_step_compiles = -1
        self.armed = False
        self.lock = RLock()
        self.depth = {
            kind: ContextVar("merlin_" + kind + "_depth", default=0)
            for kind in ("triton", "inductor")
        }

    def report(self, phase):
        with self.lock:
            self.emit(phase, self.steps, self.triton, self.inductor, self.errors)

    def compile(self, kind):
        with self.lock:
            setattr(self, kind, getattr(self, kind) + 1)
            # Emit before the existing strict monitor can raise.
            self.report("compile")

    def compiler(self, fn, kind):
        nesting = self.depth[kind]

        @wraps(fn)
        def counted(*args, **kwargs):
            depth = nesting.get()
            token = nesting.set(depth + 1)
            try:
                if depth == 0:
                    self.compile(kind)
                return fn(*args, **kwargs)
            finally:
                nesting.reset(token)
        return counted

    def step(self, fn):
        @wraps(fn)
        def counted(*args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except BaseException:
                with self.lock:
                    self.errors += 1
                self.report("error")
                raise
            # Steady state is lock-free and silent: report the first completed step,
            # then only a step whose compile count changed. Steps run on the one
            # worker thread; compiles stay counted under the lock in compile().
            self.steps += 1
            total = self.triton + self.inductor
            if total != self._last_step_compiles:
                self._last_step_compiles = total
                self.report(fn.__name__)
            return result
        return counted

    def arm(self, runtime, endpoints, runner):
        if self.armed:
            return
        previous = runtime.jit_post_compile_hook

        def triton_hook(*args, **kwargs):
            # Cached JITFunction.compile aliases bypass module-level wrappers.
            if self.depth["triton"].get() == 0:
                self.compile("triton")
            self.report("jit_specialization")
            if previous is not None:
                return previous(*args, **kwargs)

        # Prepend, including when previous is a callable HookChain.
        runtime.jit_post_compile_hook = triton_hook
        for owner, name, kind in endpoints:
            setattr(owner, name, self.compiler(getattr(owner, name), kind))
        for name in ("execute_model", "sample_tokens"):
            fn = getattr(runner, name, None)
            if callable(fn):
                setattr(runner, name, self.step(fn))
        self.armed = True
        self.report("armed")


def arm(runner):
    global _audit
    if _audit is not None:
        return
    import importlib

    import torch._inductor as inductor
    import triton
    from triton import knobs
    from triton.runtime.jit import JITFunction

    compile_fx = importlib.import_module("torch._inductor.compile_fx")
    compiler = importlib.import_module("triton.compiler")
    implementation = importlib.import_module("triton.compiler.compiler")
    # Also cover direct triton.compile calls from Inductor's lazy autotuner.
    # Count compiler entries conservatively, including persistent-cache hits.
    endpoints = [
        # Enclose both the bound compiler alias and its post-compile hook.
        (JITFunction, "_do_compile", "triton"),
        (compile_fx, "compile_fx", "inductor"),
        (inductor, "standalone_compile", "inductor"),
        (triton, "compile", "triton"),
        (compiler, "compile", "triton"),
        (implementation, "compile", "triton"),
    ]
    if not hasattr(knobs.runtime, "jit_post_compile_hook") or any(
        not callable(getattr(owner, name, None)) for owner, name, _ in endpoints
    ):
        raise RuntimeError("READY compile audit cannot instrument this runtime")
    rank = runner.vllm_config.parallel_config.rank

    def emit(phase, steps, triton, inductor, errors):
        logger.info(
            "MERLIN_READY_COMPILES pid=%d rank=%d phase=%s steps=%d "
            "triton=%d inductor=%d total=%d errors=%d",
            os.getpid(), rank, phase, steps, triton, inductor,
            triton + inductor, errors,
        )

    audit = ReadyAudit(emit)
    audit.arm(knobs.runtime, endpoints, runner)
    atexit.register(audit.report, "exit")
    _audit = audit
