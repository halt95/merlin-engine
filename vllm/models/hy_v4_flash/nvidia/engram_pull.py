# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Graph-safe Hy4 disk pull, with the PLE wait/H2D primitive.

One ordered model stream per rank, as PleOffloadLayer requires. Each of two
slots owns pinned hashes, gathered rows and separate request/ready cache lines.
D2H(hashes) -> Write(request=n) -> CPU gather -> ready=1 -> Wait/H2D -> ready=0.
The CPU clears request BEFORE publishing ready. A later use of this slot is
stream-ordered after H2D and ready=0, so neither hashes nor rows can be reused
while DMA is live. Graphs bake a slot, never a host-side alternating decision.

No CUDA call, host synchronization or table-sized allocation in the producer.
Storage errors and a stuck active transaction terminate the worker (never
publish zeros or let a graph wait forever). Maps/slots live as long as graphs.
"""

import atexit
import threading
import time

import torch
from cuda.bindings import driver as cu

from vllm.logger import init_logger
from vllm.model_executor.layers.ple_offload_layer import (
    _cuda_check,
    _ple_offload_wait_copy_raw,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.ple_offload.fatal import ple_fail_closed

_PULLS = {}
_FENCE = threading.Lock()


def _publish_fence():
    # Same CPU publication fence as v1/ple_offload/worker.py:_publish_fence.
    with _FENCE:
        pass


def _write(stream, pointer, value):
    _cuda_check(
        cu.cuStreamWriteValue32(stream, cu.CUdeviceptr(pointer), value, 0),
        "Hy4 disk stream write",
    )


class _Slot:
    def __init__(self, capacity, heads, row_bytes):
        self.ids = torch.empty(
            (capacity, heads), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.rows = torch.empty(
            (capacity, heads * row_bytes),
            dtype=torch.uint8, device="cpu", pin_memory=True,
        )
        self.flags = torch.zeros(
            32, dtype=torch.int32, device="cpu", pin_memory=True
        )
        self.flags_np = self.flags.numpy()
        self.request = int(_cuda_check(
            cu.cuMemHostGetDevicePointer(self.flags.data_ptr(), 0),
            "Hy4 disk request flag",
        )[1])
        self.ready = self.request + 16 * self.flags.element_size()
        self.active_since = None


class FlashDiskPull:
    def __init__(self, embedding, capacity, device):
        if capacity < 1:
            raise ValueError("Hy4 disk staging capacity must be positive")
        self.table = embedding.table
        self.start, self.end = embedding.vocab_start, embedding.vocab_end
        self.rank = embedding.rank
        self.key = f"hy4.engram.{self.table.layer_index}.tp{self.rank}"
        self.capacity = capacity
        self.width = (embedding.head_end - embedding.head_start) * self.table.row_bytes
        if self.key in _PULLS:
            raise RuntimeError(f"Duplicate live Hy4 disk pull: {self.key}")
        with torch.cuda.device(device):
            self.slots = [
                _Slot(capacity, embedding.head_end - embedding.head_start,
                      self.table.row_bytes)
                for _ in range(2)
            ]
        self.next_slot = 0
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        _PULLS[self.key] = self
        self.worker.start()
        self.watchdog.start()
        atexit.register(self.close)
        init_logger(__name__).info(
            "Hy4 Engram disk: %s heads=%d:%d table_pinned_bytes=0 "
            "staging_pinned_bytes=%d capacity=%d dtype=%s",
            self.key, embedding.head_start, embedding.head_end,
            sum(s.ids.numel() * 8 + s.rows.numel() + s.flags.numel() * 4
                for s in self.slots),
            capacity, self.table.dtype,
        )

    def _fatal(self, error):
        ple_fail_closed(
            where="hy4-disk-pull", rank=self.rank, layer=self.key,
            sequence=-1, error=error,
        )

    def _serve(self):
        try:
            while not self.stop.is_set():
                work = False
                for slot in self.slots:
                    n = int(slot.flags_np[0])
                    if n == 0:
                        continue
                    if not 0 < n <= self.capacity or slot.flags_np[16] != 0:
                        raise RuntimeError(
                            "Hy4 disk slot ownership/row-count violation"
                        )
                    _publish_fence()  # acquire before consuming DMA'd hashes
                    self.table.gather(
                        slot.ids[:n], slot.rows[:n], self.start, self.end
                    )
                    slot.flags_np[0] = 0
                    _publish_fence()
                    slot.flags_np[16] = 1
                    work = True
                if not work:
                    self.stop.wait(0.0001)
        except BaseException as error:
            self._fatal(error)

    def _watch(self):
        while not self.stop.wait(0.1):
            now = time.monotonic()
            for slot in self.slots:
                if slot.flags_np[0] == 0:
                    slot.active_since = None
                elif slot.active_since is None:
                    slot.active_since = now
                elif now - slot.active_since > 120:
                    self._fatal(RuntimeError("Hy4 disk gather exceeded 120 seconds"))

    def __call__(self, indices):
        if indices.shape[0] > self.capacity:
            raise RuntimeError("Hy4 disk batch exceeds staging capacity")
        output = torch.empty(
            (indices.shape[0], self.width), dtype=torch.uint8, device=indices.device
        )
        torch.ops.vllm.hy4_engram_pull(output, indices, self.key)
        return output

    def close(self):
        # Only after all forwards/graphs have finished, or during process exit.
        self.stop.set()
        self.worker.join(timeout=2)
        self.watchdog.join(timeout=2)
        if self.worker.is_alive():
            raise RuntimeError("Cannot release a live Hy4 disk gather")
        if _PULLS.get(self.key) is self:
            del _PULLS[self.key]


def _pull_impl(output: torch.Tensor, indices: torch.Tensor, key: str) -> None:
    pull = _PULLS[key]
    n = indices.shape[0]
    if n == 0:
        return
    if not 0 < n <= pull.capacity or output.shape != (n, pull.width):
        raise RuntimeError("Invalid Hy4 disk pull geometry")
    slot = pull.slots[pull.next_slot]
    pull.next_slot = (pull.next_slot + 1) % len(pull.slots)
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    # Both tensors are contiguous; the destination is pinned anonymous memory.
    _cuda_check(
        cu.cuMemcpyDtoHAsync(
            slot.ids.data_ptr(), cu.CUdeviceptr(indices.data_ptr()),
            indices.numel() * indices.element_size(), stream,
        ),
        "Hy4 hashes D2H",
    )
    _write(stream, slot.request, n)
    _ple_offload_wait_copy_raw(
        output, indices, slot.ready, slot.rows.data_ptr(), pull.width, n, key,
        record_geometry=False,
    )
    # Release immediately after DMA; later kernels read their own device output.
    _write(stream, slot.ready, 0)


def _pull_fake(output: torch.Tensor, indices: torch.Tensor, key: str) -> None:
    pass


direct_register_custom_op(
    op_name="hy4_engram_pull", op_func=_pull_impl,
    mutates_args=["output"], fake_impl=_pull_fake,
)
