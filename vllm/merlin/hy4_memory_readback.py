# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Untimed 50 ms per-rank diagnostic. No peak reset, synchronization or trimming
in the sampler. NVML v2 total-used is the product metric; CUDA free is separate.
Samples and the summary adjacent to each phase's observed minimum go to the log.
This cannot establish an unsampled instantaneous minimum or benchmark throughput.
"""

import json
import os
import threading
import time

import torch

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered

logger = init_logger(__name__)


def metrics(stats, memory, cuda_free):
    allocated = int(stats["allocated_bytes.all.current"])
    reserved = int(stats["reserved_bytes.all.current"])
    return {
        "allocated": allocated,
        "reserved": reserved,
        "reserved_minus_allocated": reserved - allocated,
        "used_minus_reserved": int(memory.used) - reserved,
        "active": int(stats.get("active_bytes.all.current", 0)),
        "inactive_split": int(stats.get("inactive_split_bytes.all.current", 0)),
        "retries": int(stats.get("num_alloc_retries", 0)),
        "ooms": int(stats.get("num_ooms", 0)),
        # These peaks belong to the engine's current reset epoch, not this phase.
        "epoch_allocated_peak": int(stats.get("allocated_bytes.all.peak", 0)),
        "epoch_reserved_peak": int(stats.get("reserved_bytes.all.peak", 0)),
        "total": int(memory.total),
        "used": int(memory.used),
        "room": int(memory.total - memory.used),
        "nvml_free": int(memory.free),
        "driver_reserved": int(memory.reserved),
        "cuda_free": int(cuda_free),
    }


class Sampler:
    def __init__(self, worker):
        from vllm.device_allocator.alloc_conf import current_alloc_conf
        from vllm.platforms import current_platform
        from vllm.third_party import pynvml as nvml

        self.device = torch.cuda.current_device()
        self.nvml = nvml
        nvml.nvmlInit()
        physical = current_platform.visible_device_id_to_physical_device_id(self.device)
        self.handle = nvml.nvmlDeviceGetHandleByIndex(physical)
        get_fraction = getattr(torch.cuda.memory, "get_per_process_memory_fraction", None)
        self.identity = {
            "rank": worker.rank, "device": self.device, "physical": physical,
            "pid": os.getpid(), "torch": torch.__version__,
            "allocator": torch.cuda.memory.get_allocator_backend(),
            "allocator_conf": current_alloc_conf(),
            "memory_fraction": get_fraction(self.device) if get_fraction else None,
            "workspace": read_registered("MERLIN_HY4_PREFILL_WORKSPACE"),
        }
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.phase = "load"
        self.minimum = None
        self.summary = None
        self.errors = 0
        self.thread = threading.Thread(target=self._loop, name="hy4-memory", daemon=True)
        self._sample()  # fail immediately if the required NVML v2 API is absent
        self.thread.start()

    def _emit(self, kind, row):
        logger.info("HY4_MEMORY %s", json.dumps(
            {**self.identity, "kind": kind, **row}, separators=(",", ":")
        ))

    def _sample(self):
        start = time.time_ns()
        # One allocator snapshot supplies memory_allocated and memory_reserved.
        stats = torch.cuda.memory_stats(self.device)
        memory = self.nvml.nvmlDeviceGetMemoryInfo(
            self.handle, version=self.nvml.nvmlMemory_v2
        )
        free, _ = torch.cuda.mem_get_info(self.device)
        row = {
            "phase": self.phase, "time_ns": start,
            "read_ns": time.time_ns() - start,
            **metrics(stats, memory, free), "errors": self.errors,
        }
        if self.minimum is None or row["room"] < self.minimum["room"]:
            self.minimum = row.copy()
            # A second, timestamped read: adjacent to the sample, not atomic with it.
            self.summary = {
                "summary_time_ns": time.time_ns(),
                "summary": torch.cuda.memory_summary(self.device, abbreviated=False),
            }
        self._emit("sample", row)
        return row

    def set_phase(self, name):
        if not isinstance(name, str) or not name or len(name) > 80:
            raise ValueError("Hy4 memory phase must be a nonempty string <= 80 characters")
        with self.lock:
            self._sample()
            self._emit("minimum", {**self.minimum, **self.summary, "errors": self.errors})
            self.phase, self.minimum, self.summary = name, None, None
            return self._sample()

    def _loop(self):
        while not self.stop.wait(0.05):
            with self.lock:
                try:
                    self._sample()
                except Exception as exc:
                    self.errors += 1
                    self._emit("error", {
                        "phase": self.phase, "time_ns": time.time_ns(),
                        "error": repr(exc), "errors": self.errors,
                    })

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            self._emit("error", {"phase": self.phase, "error": "sampler did not stop"})
            return
        try:
            self.set_phase("stopped")
        finally:
            self.nvml.nvmlShutdown()


def start(worker):
    if read_registered("MERLIN_HY4_MEMORY_READBACK"):
        worker._hy4_memory_sampler = Sampler(worker)


def mark(worker, name):
    sampler = getattr(worker, "_hy4_memory_sampler", None)
    return sampler.set_phase(name) if sampler is not None else None


def close(worker):
    sampler = getattr(worker, "_hy4_memory_sampler", None)
    if sampler is not None:
        sampler.close()
