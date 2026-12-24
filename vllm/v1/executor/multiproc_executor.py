# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
import multiprocessing
import os
import pickle
import queue
import signal
import stat
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Sequence, Sized
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Lock as LockType
from threading import Thread
from typing import Any, cast

import cloudpickle
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from vllm.distributed.ec_transfer.ec_connector.utils import ECOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dp_group,
    get_ep_group,
    get_inner_dp_world_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.envs import enable_envs_cache
from vllm.logger import configure_logging, init_logger
from vllm.merlin import compile_cache_guard
from vllm.platforms import current_platform
from vllm.tracing import instrument, maybe_init_worker_tracer
from vllm.utils import numa_utils
from vllm.utils.network_utils import (
    aiter_requires_tcp_store,
    get_distributed_init_method,
    get_file_store_init_method,
    get_ip,
    get_loopback_ip,
    get_open_port,
)
from vllm.utils.ompmultiprocessing import OMPProcessManager
from vllm.utils.system_utils import (
    _maybe_force_spawn,
    decorate_logs,
    get_mp_context,
    set_process_title,
)
from vllm.utils.torch_utils import (
    OMP_NUM_THREADS_SET_BY_VLLM,
    set_torch_threads_for_runtime,
    startup_omp_num_threads,
)
from vllm.utils.watch_dog import get_watch_dog, start_watch_dog
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor, FailureCallback
from vllm.v1.executor.vllm_net_devices import set_worker_net_device
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.ple_offload.fatal import set_fatal_notify_fd
from vllm.v1.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)


# Parent-death signal, quiet shutdown and
# worker-death helpers
_WORKER_PARENT_DEATH_SIGNAL = signal.SIGKILL
_PR_SET_PDEATHSIG = 1


def _install_worker_parent_death_signal(expected_parent_pid: int) -> None:
    """Have Linux kill this worker if its EngineCore parent exits."""
    if not sys.platform.startswith("linux"):
        return

    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int
    if (
        prctl(
            _PR_SET_PDEATHSIG,
            int(_WORKER_PARENT_DEATH_SIGNAL),
            0,
            0,
            0,
        )
        != 0
    ):
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))

    # The parent can exit between spawning this process and the prctl call.
    # Once prctl is installed, a later exit is covered by the kernel.
    if os.getppid() != expected_parent_pid:
        os.kill(os.getpid(), _WORKER_PARENT_DEATH_SIGNAL)
        os._exit(1)


# Grace and post-SIGTERM wait, after a worker's death, for survivors that never
# started their shutdown (see MultiprocExecutor._ensure_worker_termination).
_FAILED_WORKER_WAIT_S = 1.0
_FAILED_DRAIN_GRACE_S = 2.0
# How long the worker monitor waits for the
# owner's own signal handler when a worker has exited with code 0. A signal sent
# to the whole process group (Ctrl-C) reaches the workers and the EngineCore
# together; the EngineCore records it only once its main thread runs Python.
_SIGNAL_STOP_WAIT_S = 1.0
# How much longer than the workers'
# grace period a second caller of shutdown() waits for the first one: the
# termination ladder's SIGTERM wait (4 s) and some room for SIGKILL.
_WORKER_STOP_WAIT_MARGIN_S = 10.0
# Per-worker shared byte (WorkerProcHandle.shutdown_state): written by the
# worker in worker_main's finally, read by the executor's termination ladder.
_SHUTDOWN_NOT_STARTED = 0
_SHUTDOWN_STARTED = 1
_SHUTDOWN_DONE = 2


def _exited_on_shutdown_signal(executor: Any, proc: BaseProcess) -> bool:
    """Whether `proc` exited 0 and the executor's owner has a shutdown signal.

    Any other exit code, or no signal within _SIGNAL_STOP_WAIT_S, is a worker
    death as before.
    """
    requested = getattr(executor, "shutdown_requested", None)
    if requested is None or proc.exitcode != 0:
        return False
    deadline = time.monotonic() + _SIGNAL_STOP_WAIT_S
    while not (requested() or getattr(executor, "shutting_down", False)):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


class WorkerShutdownRequested(RuntimeError):
    """The busy loop's dequeue was cancelled by a shutdown request.

    Raised only by WorkerProc.worker_busy_loop when the RPC broadcast queue
    reports its own cancellation (shm_broadcast: RuntimeError("cancelled")
    after MessageQueue.shutdown(), which the death-pipe monitor calls once the
    parent closes the pipe). worker_main takes the orderly exit path on this
    type only; any other exception is a failure, even one that races a
    shutdown request. Subclasses RuntimeError so existing catchers still match.
    """


def _exit_worker_process(exit_code: int) -> None:
    """End a worker process whose orderly shutdown has already run.

    Called after WorkerProc.shutdown(destroy_distributed=False): the FINAL
    DRAIN, the instrumentation flushes and the PLE offload / shared-memory
    cleanup are done. What would remain is process-exit-only teardown --
    destroying the NCCL communicators (PyNcclCommunicator.destroy joins its
    ncclCommAbort thread for up to 5 s per communicator while CUDA graphs that
    captured NCCL ops are still alive) and interpreter finalization (CUDA
    context, allocator pools). The driver and kernel reclaim all of it at
    process exit, and without this the executor's 5 s grace expired and the
    worker was SIGKILLed at ~9 s anyway. Flush the logs,
    then leave.
    """
    logger.info(
        "[shutdown] WorkerProc: shutdown complete; exiting process (code %d) "
        "without distributed teardown",
        exit_code,
    )
    try:
        import logging

        logging.shutdown()
    except Exception:  # noqa: BLE001 -- the exit must happen regardless
        pass
    for stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            stream.flush()
    os._exit(exit_code)


def _worker_exit_waitables(
    procs: Sequence[BaseProcess],
) -> list[tuple[Any, BaseProcess, int | None]]:
    """What the worker monitor waits on to learn that a worker process exited.

    A pidfd (Linux >= 5.3) where possible: it becomes readable when the process
    itself exits. proc.sentinel is only the read end of a pipe whose write end
    the worker holds, so it reports the exit of the LAST process holding that
    write end -- and anything the worker fork+execs inherits it. Every PLE-
    owning worker does: registering its host buffers under the "file_system"
    sharing strategy starts a torch_shm_manager child, which keeps the write
    end, and which lives while any client -- rank 0's PLE child, for a TP1
    worker's buffers -- still maps them. A worker that dies then stays a
    zombie whose sentinel never fires, and the engine hangs.

    Returns (waitable, proc, pidfd-to-close-or-None) per process, falling back
    to the sentinel where no pidfd can be opened.
    """
    pidfd_open = getattr(os, "pidfd_open", None)
    waitables: list[tuple[Any, BaseProcess, int | None]] = []
    try:
        for proc in procs:
            pidfd: int | None = None
            pid = getattr(proc, "pid", None)
            if pidfd_open is not None and pid is not None:
                try:
                    pidfd = pidfd_open(pid)
                except OSError:
                    # ESRCH (already reaped) or no pidfd support: the sentinel.
                    pidfd = None
            try:
                waitable = pidfd if pidfd is not None else proc.sentinel
                waitables.append((waitable, proc, pidfd))
            except BaseException:
                # Not yet in `waitables`: the outer handler would miss it.
                if pidfd is not None:
                    os.close(pidfd)
                raise
    except BaseException:
        # Nothing is handed out on failure: close what was opened.
        for _, _, opened in waitables:
            if opened is not None:
                with suppress(OSError):
                    os.close(opened)
        raise
    return waitables


def _make_inherited_pipes_close_on_exec() -> None:
    """Keep this worker's inherited pipe fds out of the programs it execs.

    Under the spawn start method multiprocessing hands the worker its end of
    the sentinel pipe (and the ready / death pipes) as INHERITABLE fds, so any
    program the worker fork+execs keeps them open: the torch_shm_manager that
    the PLE host-buffer registration starts did, and outlived the worker, so
    neither the sentinel nor the ready pipe reported its death.
    Nothing this process execs needs them -- multiprocessing children get
    their fds passed explicitly, subprocess closes them by default -- so mark
    every inherited pipe above stderr close-on-exec. The executor's pidfd
    wait is the primary detection; this only stops the leak at its source.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        fds = [int(name) for name in os.listdir("/proc/self/fd")]
    except (OSError, ValueError):
        return
    for fd in fds:
        if fd <= 2:
            continue
        try:
            if stat.S_ISFIFO(os.fstat(fd).st_mode) and os.get_inheritable(fd):
                os.set_inheritable(fd, False)
        except OSError:
            # The listing's own directory fd, or one closed since.
            continue


class ExceptionWithKVConnectorOutput(Exception):
    """Carries a worker's KV connector output along with its failure."""

    def __init__(self, error_msg: str, kv_connector_output: KVConnectorOutput | None):
        super().__init__(error_msg)
        self.kv_connector_output = kv_connector_output


class FutureWrapper(Future):
    def __init__(
        self,
        futures_queue: deque["FutureWrapper"],
        get_response: Callable[[], Any],
        aggregate: Callable = lambda x: x,
        response_ready: Callable[[], bool] | None = None,
        wait_for_response: Callable[[Sized, float], None] | None = None,
    ):
        self.futures_queue = futures_queue
        self.get_response = get_response
        self.aggregate = aggregate
        # Non-blocking check for whether get_response() can return without
        # waiting. If None, poll() treats the response as ready (and blocks).
        self.response_ready = response_ready
        # Spins until get_response() is ready, the given collection is non-empty
        # or time.monotonic() reaches the given deadline.
        self.wait_for_response = wait_for_response
        super().__init__()
        self.futures_queue.appendleft(self)

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        # Drain any futures ahead of us in the queue.
        while not self.done():
            future = self.futures_queue.pop()
            future._wait_for_response()
        return super().result()

    def poll(self) -> bool:
        while not self.done():
            future = self.futures_queue[-1]
            if future.response_ready is not None and not future.response_ready():
                return False
            self.futures_queue.pop()
            future._wait_for_response()
        return True

    def wait_briefly(self, pending: Sized, deadline: float) -> None:
        """Wait for the oldest uncollected response, until `pending` is non-empty
        or time.monotonic() reaches `deadline`. Call after poll() returns False."""
        wait_for_response = self.futures_queue[-1].wait_for_response
        if wait_for_response is not None:
            wait_for_response(pending, deadline)

    def _wait_for_response(self):
        try:
            response = self.aggregate(self.get_response())
            with suppress(InvalidStateError):
                self.set_result(response)
        except Exception as e:
            with suppress(InvalidStateError):
                self.set_exception(e)


class MultiprocExecutor(Executor):
    supports_pp: bool = True

    def __init__(self, vllm_config: VllmConfig, monitor_workers: bool = True):
        self.monitor_workers = monitor_workers
        super().__init__(vllm_config)

    def _init_executor(self) -> None:
        # Call self.shutdown at exit to clean up
        # and ensure workers will be terminated.
        self._finalizer = weakref.finalize(self, self.shutdown)
        self.is_failed = False
        self.failure_callback: FailureCallback | None = None
        # Set by the owner (EngineCoreProc):
        # true once it has received SIGTERM/SIGINT. stopped_by_signal is set by
        # the monitor when a worker's clean exit is that same signal's doing.
        self.shutdown_requested: Callable[[], bool] | None = None
        self.stopped_by_signal = False
        # (name, exit code) of workers
        # that ended an orderly shutdown with an error, or whose death the
        # monitor reported (code None: a fatal fault, still exiting).
        self.shutdown_worker_failures: list[tuple[str, int | None]] = []

        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size, (
            f"world_size ({self.world_size}) must be equal to the "
            f"tensor_parallel_size ({tp_size}) x pipeline"
            f"_parallel_size ({pp_size}) x prefill_context"
            f"_parallel_size ({pcp_size}). "
        )

        num_local_procs = self.local_world_size * max(
            1, self.parallel_config.data_parallel_size_local
        )
        set_multiprocessing_worker_envs(num_local_procs)

        if aiter_requires_tcp_store():
            distributed_init_method = get_distributed_init_method(
                get_loopback_ip(), get_open_port()
            )
        else:
            distributed_init_method = get_file_store_init_method()
        self.rpc_broadcast_mq: MessageQueue | None = None
        scheduler_output_handle: Handle | None = None
        # Initialize worker and set up message queues for SchedulerOutputs
        # and ModelRunnerOutputs
        if self.parallel_config.node_rank_within_dp == 0:
            # For leader node within each dp rank,
            # each dp will have its own leader multiproc executor.
            max_chunk_bytes = envs.VLLM_MQ_MAX_CHUNK_BYTES_MB * 1024 * 1024
            mq_connect_ip = get_ip()
            logger.info(
                "DP group leader: node_rank=%d, node_rank_within_dp=%d, "
                "master_addr=%s, mq_connect_ip=%s (local), "
                "world_size=%d, local_world_size=%d",
                self.parallel_config.node_rank,
                self.parallel_config.node_rank_within_dp,
                self.parallel_config.master_addr,
                mq_connect_ip,
                self.world_size,
                self.local_world_size,
            )
            self.rpc_broadcast_mq = MessageQueue(
                self.world_size,
                self.local_world_size,
                max_chunk_bytes=max_chunk_bytes,
                connect_ip=mq_connect_ip,
                enable_shm_tensor_arena=(self.parallel_config.enable_shm_tensor_arena),
            )
            scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
        # Create workers
        context = get_mp_context()
        shared_worker_lock = context.Lock()
        unready_workers: list[UnreadyWorkerProcHandle] = []
        success = False
        try:
            global_start_rank = (
                self.local_world_size * self.parallel_config.node_rank_within_dp
            )
            # When using fork, keep track of socket file descriptors that are
            # inherited by the worker, so that we can close them in subsequent
            # workers
            inherited_fds: list[int] | None = (
                [] if context.get_start_method() == "fork" else None
            )

            # For CPU backend only, to setup OpenMP threads affinity
            cpu_omp_manager = OMPProcessManager(self.vllm_config)

            def start_worker(local_rank: int) -> UnreadyWorkerProcHandle:
                global_rank = global_start_rank + local_rank
                with cpu_omp_manager.configure_omp_envs(
                    rank=global_rank, local_rank=local_rank
                ):
                    return WorkerProc.make_worker_process(
                        vllm_config=self.vllm_config,
                        local_rank=local_rank,
                        rank=global_rank,
                        distributed_init_method=distributed_init_method,
                        input_shm_handle=scheduler_output_handle,
                        shared_worker_lock=shared_worker_lock,
                        is_driver_worker=self._is_driver_worker(global_rank),
                        inherited_fds=inherited_fds,
                    )

            if self._can_start_workers_concurrently(inherited_fds):
                # Start workers in parallel to overlap their slow spawn imports.
                self._start_workers_concurrently(start_worker, unready_workers)
            else:
                for local_rank in range(self.local_world_size):
                    unready_worker_handle = start_worker(local_rank)
                    unready_workers.append(unready_worker_handle)
                    if inherited_fds is not None:
                        death_writer = unready_worker_handle.death_writer
                        assert death_writer is not None
                        inherited_fds.append(death_writer.fileno())
                        inherited_fds.append(unready_worker_handle.ready_pipe.fileno())

                        inherited_fds.append(unready_worker_handle.fault_reader.fileno())

            # Workers must be created before wait_for_ready to avoid
            # deadlock, since worker.init_device() does a device sync.

            # Wait for all local workers to be ready.
            self.workers = WorkerProc.wait_for_ready(unready_workers)

            # The workers have inherited their thread count (see
            # set_multiprocessing_worker_envs); this process only schedules, so
            # it gets no benefit from torch intra-op parallelism, just CPU
            # contention with them.
            set_torch_threads_for_runtime()

            # Start background thread to monitor worker health if not in headless mode.
            if self.monitor_workers:
                self.start_worker_monitor()

            self.response_mqs = []
            # Only leader node have remote response mqs
            if self.parallel_config.node_rank_within_dp == 0:
                for rank in range(self.world_size):
                    if rank < self.local_world_size:
                        local_message_queue = self.workers[rank].worker_response_mq
                        assert local_message_queue is not None
                        self.response_mqs.append(local_message_queue)
                    else:
                        remote_message_queue = self.workers[0].peer_worker_response_mqs[
                            rank
                        ]
                        assert remote_message_queue is not None
                        self.response_mqs.append(remote_message_queue)

            # Ensure message queues are ready. Will deadlock if re-ordered
            # Must be kept consistent with the WorkerProc.

            # Wait for all input mqs to be ready.
            if self.rpc_broadcast_mq is not None:
                self.rpc_broadcast_mq.wait_until_ready()
            # Wait for all remote response mqs to be ready.
            for response_mq in self.response_mqs:
                response_mq.wait_until_ready()

            self.futures_queue = deque[FutureWrapper]()

            self._post_init_executor()

            success = True
        finally:
            if not success:
                # Clean up the worker procs if there was a failure.
                # Close death_writers first to signal workers to exit
                for uw in unready_workers:
                    if uw.death_writer is not None:
                        uw.death_writer.close()
                        uw.death_writer = None
                self._ensure_worker_termination([uw.proc for uw in unready_workers])

        self.output_rank = self._get_output_rank()

    def get_response_mqs(self, unique_reply_rank: int = -1) -> list[MessageQueue]:
        assert unique_reply_rank >= -1 and unique_reply_rank < self.world_size, (
            f"unique_reply_rank must be -1 or < world_size,"
            f"unique_reply_rank = {unique_reply_rank}, "
            f"world_size={self.world_size}"
        )
        ranks = (
            [unique_reply_rank] if unique_reply_rank != -1 else range(self.world_size)
        )
        return [self.workers[rank].worker_response_mq for rank in ranks]

    def _get_parallel_sizes(self) -> tuple[int, int, int]:
        self.world_size = self.parallel_config.world_size
        assert self.world_size % self.parallel_config.nnodes_within_dp == 0, (
            f"global world_size ({self.parallel_config.world_size}) must be "
            f"divisible by nnodes_within_dp "
            f"({self.parallel_config.nnodes_within_dp}). "
        )
        self.local_world_size = self.parallel_config.local_world_size
        tp_size = self.parallel_config.tensor_parallel_size
        pp_size = self.parallel_config.pipeline_parallel_size
        pcp_size = self.parallel_config.prefill_context_parallel_size
        return tp_size, pp_size, pcp_size

    def _post_init_executor(self) -> None:
        pass

    def _is_driver_worker(self, rank: int) -> bool:
        return rank % self.parallel_config.tensor_parallel_size == 0

    def _can_start_workers_concurrently(self, inherited_fds: list[int] | None) -> bool:
        """Whether the local workers can be started from parallel threads.

        Only safe with spawn (fork passes inherited fds from one worker to the
        next) and when nothing changes process-global state around each start:
        OpenMP env setup on the CPU backend and the NUMA numactl wrapper both
        patch os.environ / the multiprocessing executable per worker.
        """
        return (
            inherited_fds is None
            and self.local_world_size > 1
            and not current_platform.is_cpu()
            and not self.parallel_config.numa_bind
        )

    def _start_workers_concurrently(
        self,
        start_worker: Callable[[int], "UnreadyWorkerProcHandle"],
        unready_workers: list["UnreadyWorkerProcHandle"],
    ) -> None:
        """Start all local workers from threads, raising the first failure.

        Every worker that did start is appended to `unready_workers` in rank
        order, even if another one failed or the caller was interrupted, so
        that cleanup terminates it.
        """
        started: list[UnreadyWorkerProcHandle | None] = [None] * self.local_world_size

        def start_and_record(local_rank: int) -> None:
            started[local_rank] = start_worker(local_rank)

        try:
            with ThreadPoolExecutor(max_workers=self.local_world_size) as pool:
                futures = [
                    pool.submit(start_and_record, local_rank)
                    for local_rank in range(self.local_world_size)
                ]
        finally:
            unready_workers.extend(h for h in started if h is not None)
        for future in futures:
            future.result()

    def start_worker_monitor(self, inline=False) -> None:
        workers = self.workers
        self_ref = weakref.ref(self)

        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        exit_waitables = _worker_exit_waitables([h.proc for h in workers])

        def monitor_workers():
            exit_to_handle = {
                w: h for (w, _, _), h in zip(exit_waitables, workers)
            }
            fault_to_handle = {
                h.fault_reader: h
                for h in workers
                if getattr(h, "fault_reader", None) is not None
            }
            waiting: list[Any] = list(exit_to_handle) + list(fault_to_handle)
            handle = None
            reported_fatal = False
            try:
                while handle is None:
                    ready = multiprocessing.connection.wait(waiting)
                    for obj in ready:
                        if obj in exit_to_handle:
                            handle = exit_to_handle[obj]
                            break
                        try:
                            data = os.read(obj.fileno(), 1)
                        except OSError:
                            data = b""
                        if data:
                            handle = fault_to_handle[obj]
                            reported_fatal = True
                            break
                        waiting.remove(obj)
            finally:
                for _, _, pidfd in exit_waitables:
                    if pidfd is not None:
                        with suppress(OSError):
                            os.close(pidfd)
            _self = self_ref()
            if not _self or getattr(_self, "shutting_down", False):
                logger.debug("MultiprocWorkerMonitor: shutdown already initiated")
                return
            proc = handle.proc
            # A worker that exits 0 because
            # the shutdown signal reached it directly is not a failure.
            if not reported_fatal and _exited_on_shutdown_signal(_self, proc):
                if getattr(_self, "shutting_down", False):
                    return
                logger.info(
                    "[shutdown] Executor: worker %s exited on the shutdown "
                    "signal (exit code 0); stopping the executor",
                    proc.name,
                )
                _self.stopped_by_signal = True
                _self.shutdown()
                callback = _self.failure_callback
                if callback is not None:
                    _self.failure_callback = None
                    callback()
                return
            # Noted before is_failed is
            # set, for an owner that is leaving on a signal at this moment.
            _self.__dict__.setdefault("shutdown_worker_failures", []).append(
                (proc.name, proc.exitcode)
            )
            _self.is_failed = True
            if reported_fatal:
                logger.error(
                    "Worker proc %s reported a fatal fault (fail-closed) and is "
                    "exiting; shutting down executor without waiting for its "
                    "process teardown. executor_shutdown_monotonic=%.9f",
                    proc.name,
                    time.monotonic(),
                )
            else:
                logger.error(
                    "Worker proc %s died unexpectedly (exit code: %s), "
                    "shutting down executor. executor_shutdown_monotonic=%.9f",
                    proc.name,
                    proc.exitcode,
                    time.monotonic(),
                )
            _self.shutdown()
            callback = _self.failure_callback
            if callback is not None:
                _self.failure_callback = None
                callback()

        if not inline:
            try:
                Thread(
                    target=monitor_workers, daemon=True, name="MultiprocWorkerMonitor"
                ).start()
            except BaseException:
                for _, _, pidfd in exit_waitables:
                    if pidfd is not None:
                        with suppress(OSError):
                            os.close(pidfd)
                raise
            return

        monitor_workers()

    def register_failure_callback(self, callback: FailureCallback):
        if self.is_failed or getattr(self, "stopped_by_signal", False):
            callback()
        else:
            self.failure_callback = callback

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def execute_dummy_batch(self) -> list[SchedulerIterationDetails] | None:
        return self.collective_rpc(
            "execute_dummy_batch",
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        # OPTIMIZATION: Get output only from a single worker (output_rank)
        return self.collective_rpc(
            "take_draft_token_ids",
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )


    # This check bounds boot waits, not profiling time.
    def _check_profile_workers(self) -> None:
        for worker in self.workers:
            exitcode = worker.proc.exitcode
            if exitcode is not None:
                self.is_failed = True
                raise RuntimeError(
                    "Engine core initialization failed: "
                    f"worker rank {worker.rank} ({worker.proc.name}) died during "
                    "determine_available_memory/profile run "
                    f"(exit code: {exitcode})."
                )

    def _dequeue_profile_response(self, mq: MessageQueue, deadline: float | None):
        while True:
            self._check_profile_workers()
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            timeout = 0.1 if remaining is None else min(0.1, remaining)
            try:
                return mq.dequeue(timeout=timeout)
            except TimeoutError:
                # A different PP rank can die while this rank waits in NCCL.
                self._check_profile_workers()
                if deadline is not None and time.monotonic() >= deadline:
                    raise
            except RuntimeError:
                # The worker monitor can cancel the queue during this wait.
                self._check_profile_workers()
                raise

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: KVOutputAggregator | None = None,
        ec_output_aggregator: ECOutputAggregator | None = None,
    ) -> Any:
        """Returns single result if unique_reply_rank and/or an output
        aggregator is provided, otherwise list."""
        # Retain rank on pre-existing failure.
        if method == "determine_available_memory":
            self._check_profile_workers()
        # Take the queues before looking at the
        # flags: the monitor sets the flag first and drops the queues later, so a
        # call that passes the check below never runs into a dropped queue.
        rpc_broadcast_mq = self.rpc_broadcast_mq
        all_response_mqs: Sequence[MessageQueue] = getattr(self, "response_mqs", ())
        if getattr(self, "stopped_by_signal", False):
            raise RuntimeError("Executor failed.")
        assert rpc_broadcast_mq is not None, (
            "collective_rpc should not be called on follower node"
        )
        if self.is_failed:
            raise RuntimeError("Executor failed.")

        deadline = None if timeout is None else time.monotonic() + timeout
        kwargs = kwargs or {}

        aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a]
        aggregate: Callable[[Any], Any]
        if aggregators:
            output_rank = None

            def _aggregate(outputs: Any) -> Any:
                # Each aggregator merges its own connector's output onto
                # outputs[output_rank] in place and returns it, so chaining is safe.
                rank = unique_reply_rank or 0
                result = outputs[rank]
                for a in aggregators:
                    result = a.aggregate(outputs, output_rank=rank)
                return result

            aggregate = _aggregate
        else:
            output_rank = unique_reply_rank
            aggregate = lambda x: x

        if isinstance(method, str):
            send_method = method
        else:
            send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
        rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))

        response_mqs = all_response_mqs
        if output_rank is not None:
            response_mqs = (response_mqs[output_rank],)

        def get_response():
            responses = []
            has_failure = False

            for mq in response_mqs:
                dequeue_timeout = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                try:
                    # No serving RPC polling.
                    if method == "determine_available_memory":
                        status, result = self._dequeue_profile_response(mq, deadline)
                    else:
                        status, result = mq.dequeue(timeout=dequeue_timeout)
                except TimeoutError as e:
                    raise TimeoutError(f"RPC call to {method} timed out.") from e

                if status == WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT:
                    if (
                        not self.vllm_config.parallel_config.enable_fault_tolerance
                        or self.is_failed
                    ):
                        raise RuntimeError("Worker failed with KV connector output")
                    has_failure = True
                    assert isinstance(result, KVConnectorOutput)
                    responses.append(result)
                elif status != WorkerProc.ResponseStatus.SUCCESS:
                    if (
                        not self.vllm_config.parallel_config.enable_fault_tolerance
                        or self.is_failed
                    ):
                        raise RuntimeError(
                            f"Worker failed with error '{result}', please check the"
                            " stack trace above for the root cause"
                        )
                    has_failure = True
                else:
                    responses.append(result)

            if has_failure:
                kv_connector_outputs: list[KVConnectorOutput | None] = []
                for resp in responses:
                    if isinstance(resp, KVConnectorOutput):
                        kv_connector_outputs.append(resp)
                    elif resp is not None and hasattr(resp, "kv_connector_output"):
                        kv_output = resp.kv_connector_output
                        if kv_output is not None:
                            kv_connector_outputs.append(kv_output)

                if kv_connector_outputs and kv_output_aggregator is not None:
                    kv_output_aggregator.ft_defer_kv_connector_outputs(
                        kv_connector_outputs
                    )

                raise RuntimeError("One or more workers failed")

            return responses[0] if output_rank is not None else responses

        def wait_for_response(pending: Sized, deadline: float) -> None:
            for mq in response_mqs:
                if not mq.readable():
                    mq.spin_until_readable(pending, deadline)
                    return

        future = FutureWrapper(
            self.futures_queue,
            get_response=get_response,
            aggregate=aggregate,
            response_ready=lambda: all(mq.readable() for mq in response_mqs),
            wait_for_response=wait_for_response,
        )

        return future if non_block else future.result()

    @staticmethod
    def _ensure_worker_termination(
        worker_procs: list[BaseProcess],
        *,
        after_failure: bool = False,
        shutdown_states: list[Any] | None = None,
    ):
        """Ensure that all worker processes are terminated. Assumes workers have
        received termination requests. Waits for processing, then sends
        termination and kill signals if needed.

        after_failure: a worker already died. Survivors split in two. Those
        that never started WorkerProc.shutdown() are parked in a collective
        with the dead rank (NCCL / gloo, in C, where neither the grace nor a
        SIGTERM reaches them): they get _FAILED_WORKER_WAIT_S to start
        their shutdown, then SIGTERM, then SIGKILL after as long again. Those
        whose shutdown_states entry shows the shutdown started (FINAL DRAIN,
        flushes) get _FAILED_DRAIN_GRACE_S from the start of the ladder, then
        SIGTERM, then SIGKILL after _FAILED_WORKER_WAIT_S: a started shutdown
        can itself block on the dead rank (the drain's device synchronize
        waits on work paired with it). A worker with no state (None,
        or no shutdown_states) counts as parked. The orderly ladder (no
        failure) is unchanged.
        """
        grace_s = float(envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
        term_wait_s = 4.0

        def wait_for_termination(procs, timeout):
            if not time:
                # If we are in late stage shutdown, the interpreter may replace
                # `time` with `None`.
                return all(not proc.is_alive() for proc in procs)
            # Monotonic: a wall-clock step must not cut or stretch the grace.
            start_time = time.monotonic()
            while time.monotonic() - start_time < timeout:
                if all(not proc.is_alive() for proc in procs):
                    return True
                time.sleep(0.1)
            return False

        active_procs = lambda: [proc for proc in worker_procs if proc.is_alive()]
        initial_count = len(active_procs())

        # Give processes time to clean themselves up properly first
        logger.info(
            "[shutdown] Executor: waiting for worker exit count=%d",
            initial_count,
        )
        if after_failure and time:
            start = time.monotonic()
            states = list(shutdown_states or [None] * len(worker_procs))

            def parked() -> list[BaseProcess]:
                return [
                    proc
                    for proc, state in zip(worker_procs, states)
                    if proc.is_alive()
                    and (state is None or state.value == _SHUTDOWN_NOT_STARTED)
                ]

            if not wait_for_termination(active_procs(), _FAILED_WORKER_WAIT_S):
                stuck = parked()
                if stuck:
                    logger.warning(
                        "[shutdown] Executor: workers parked after a worker "
                        "failure (shutdown not started); sending SIGTERM count=%d",
                        len(stuck),
                    )
                    for p in stuck:
                        p.terminate()
                    if not wait_for_termination(stuck, _FAILED_WORKER_WAIT_S):
                        stuck = [p for p in stuck if p.is_alive()]
                        logger.warning(
                            "[shutdown] Executor: parked workers still running "
                            "after SIGTERM; sending SIGKILL count=%d",
                            len(stuck),
                        )
                        for p in stuck:
                            p.kill()
            # Workers that started their shutdown get a BOUNDED grace, counted
            # from the start of this ladder, then SIGTERM, then SIGKILL.
            grace_s = max(0.0, _FAILED_DRAIN_GRACE_S - (time.monotonic() - start))
            term_wait_s = _FAILED_WORKER_WAIT_S
        if wait_for_termination(active_procs(), timeout=grace_s):
            logger.info_once("[shutdown] Executor: all workers exited gracefully")
            return

        # Send SIGTERM if still running
        remaining = active_procs()
        logger.warning(
            "[shutdown] Executor: workers still running after grace period; "
            "sending SIGTERM count=%d",
            len(remaining),
        )
        for p in remaining:
            p.terminate()
        if not wait_for_termination(active_procs(), term_wait_s):
            # Send SIGKILL if still running
            remaining = active_procs()
            logger.warning(
                "[shutdown] Executor: workers still running after SIGTERM; "
                "sending SIGKILL count=%d",
                len(remaining),
            )
            for p in remaining:
                p.kill()

    def _record_shutdown_worker_failures(self, workers) -> None:
        """Note workers that ended an orderly shutdown with an error.

        A worker whose shutdown raised (for example a fatal guard hit found by
        the final drain) exits with code 1, and nothing else reads it. SIGTERM
        and SIGKILL are the termination ladder's own signals to a slow worker,
        which it already logs; any other exit status is a failure. After a
        worker death the monitor has reported the failure already.
        """
        if getattr(self, "is_failed", False):
            return
        failures = self.__dict__.setdefault("shutdown_worker_failures", [])
        for w in workers:
            code = getattr(w.proc, "exitcode", None)
            if code in (None, 0, -signal.SIGTERM, -signal.SIGKILL):
                continue
            if (w.proc.name, code) in failures:
                continue  # read by an earlier call
            failures.append((w.proc.name, code))
            logger.error(
                "[shutdown] Executor: worker %s ended its shutdown with an "
                "error (exit code: %s)",
                w.proc.name,
                code,
            )

    def _stop_workers(self) -> None:
        """Stop the worker processes; shutdown() calls it once."""
        workers = getattr(self, "workers", None) or []
        logger.debug("[shutdown] Executor: start worker_count=%d", len(workers))
        self.shutting_down = True
        if not workers:
            return

        # Make sure all the worker processes are terminated first.
        for w in workers:
            # Close death_writer to signal child processes to exit
            if w.death_writer is not None:
                w.death_writer.close()
                w.death_writer = None
        self._ensure_worker_termination(
            [w.proc for w in workers],
            after_failure=getattr(self, "is_failed", False),
            shutdown_states=[getattr(w, "shutdown_state", None) for w in workers],
        )

        for w in workers:
            # Shutdown response queues
            if w.worker_response_mq is not None:
                w.worker_response_mq.shutdown()
                w.worker_response_mq = None

    def shutdown(self):
        """Properly shut down the executor and its workers."""
        # The worker monitor (a daemon
        # thread) and the owner's main thread can both get here. The second one
        # waits until the first has stopped the workers: if the main thread
        # returned earlier, the process would end and take the monitor, and the
        # exit codes it was about to read, with it. The wait is bounded, and the
        # lock is re-entrant, so a nested call from the same thread passes.
        lock = self.__dict__.setdefault("_worker_stop_lock", threading.RLock())
        wait_s = float(envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
        wait_s += _WORKER_STOP_WAIT_MARGIN_S
        locked = lock.acquire(timeout=wait_s)
        try:
            if not locked:
                logger.warning(
                    "[shutdown] Executor: another thread is still stopping the "
                    "workers after %.0f s; going on without it",
                    wait_s,
                )
            elif not getattr(self, "shutting_down", False):
                self._stop_workers()
            # Also after a wait that ran out or a stop that raised: whatever
            # has exited by now is read here.
            self._record_shutdown_worker_failures(getattr(self, "workers", None) or [])
        finally:
            if locked:
                lock.release()

        if rpc_broadcast_mq := getattr(self, "rpc_broadcast_mq", None):
            rpc_broadcast_mq.shutdown()
            self.rpc_broadcast_mq = None
        if response_mqs := getattr(self, "response_mqs", None):
            for mq in response_mqs:
                mq.shutdown()
            self.response_mqs = []

        logger.debug_once("[shutdown] Executor: complete")

    def check_health(self) -> None:
        self.collective_rpc("check_health", timeout=10)
        return

    def _get_output_rank(self) -> int:
        # Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1
        # (the first TP worker of the last PP stage).
        # Example:
        # Assuming TP=8, PP=4, then the world_size=32
        # 0-7, PP rank 0
        # 8-15, PP rank 1
        # 16-23, PP rank 2
        # 24-31, PP rank 3
        # so world_size - tp_size = 32 - 8 = 24 should be PP rank = -1 (i.e. 3)
        return (
            self.world_size
            - self.parallel_config.tensor_parallel_size
            * self.parallel_config.prefill_context_parallel_size
        )

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


@dataclass(slots=True)
class UnreadyWorkerProcHandle:
    """WorkerProcess handle before READY."""

    proc: BaseProcess
    rank: int
    ready_pipe: Connection
    death_writer: Connection | None = None
    shutdown_state: Any = None
    fault_reader: Connection | None = None


@dataclass(slots=True)
class WorkerProcHandle:
    proc: BaseProcess
    rank: int
    # The worker process writes to this MQ in single-node mode
    worker_response_mq: MessageQueue | None
    # This is only non empty on driver node,
    # the peer worker process i writes to MQ
    # `peer_worker_response_mqs[i]`
    peer_worker_response_mqs: list[MessageQueue | None]
    death_writer: Connection | None = None
    # Shared byte: _SHUTDOWN_NOT_STARTED / _STARTED / _DONE (worker writes).
    shutdown_state: Any = None
    # Read end of the worker's fault pipe (see start_worker_monitor).
    fault_reader: Connection | None = None

    @classmethod
    def from_unready_handle(
        cls,
        unready_handle: UnreadyWorkerProcHandle,
        worker_response_mq: MessageQueue | None,
        peer_worker_response_mqs: list[MessageQueue | None],
    ) -> "WorkerProcHandle":
        return cls(
            proc=unready_handle.proc,
            rank=unready_handle.rank,
            worker_response_mq=worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
            death_writer=unready_handle.death_writer,
            shutdown_state=unready_handle.shutdown_state,
            fault_reader=unready_handle.fault_reader,
        )


class WorkerProc:
    """Wrapper that runs one Worker in a separate process."""

    READY_STR = "READY"
    rpc_broadcast_mq: MessageQueue | None
    worker_response_mq: MessageQueue | None

    def _init_message_queues(
        self, input_shm_handle: Handle, vllm_config: VllmConfig
    ) -> None:
        if vllm_config.parallel_config.nnodes_within_dp == 1:
            # Initialize MessageQueue for receiving SchedulerOutput
            self.rpc_broadcast_mq = MessageQueue.create_from_handle(
                input_shm_handle, self.worker.rank
            )

            # Initializes a message queue for sending the model output
            self.worker_response_mq = MessageQueue(1, 1)
            self.peer_response_handles = []
        else:
            # Initialize remote MessageQueue for receiving SchedulerOutput across nodes
            self.rpc_broadcast_mq = get_inner_dp_world_group().create_mq_broadcaster(
                external_writer_handle=input_shm_handle,
                # Since there is external_writer_handle from executor proc,
                # where the ready signal from actual writer is sent out of the
                # create_mq_broadcaster method and after this setup, we make it
                # non blocking. The handshake will be triggered when
                # worker.rpc_broadcast_mq.wait_until_ready() is called
                blocking=False,
            )
            # Initializes remote message queue for sending the model output to the
            # driver worker, exposing peer_response_handles for driver worker
            # that include handles for all ranks
            self.worker_response_mq, self.peer_response_handles = (
                get_inner_dp_world_group().create_single_reader_mq_broadcasters(
                    reader_rank_in_group=0
                )
            )

    @instrument(span_name="Worker init")
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        shared_worker_lock: LockType,
        is_driver_worker: bool,
    ):
        self.rank = rank
        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
        # TODO: move `init_worker` to executor level as a collective rpc call
        all_kwargs: list[dict] = [
            {} for _ in range(vllm_config.parallel_config.world_size)
        ]
        all_kwargs[local_rank] = {
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "is_driver_worker": is_driver_worker,
            "shared_worker_lock": shared_worker_lock,
        }
        wrapper.init_worker(all_kwargs)
        self.worker = wrapper

        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )

        # Load model
        self.worker.init_device()
        # PLE pull transport: DP0/TP0 starts the CPU-only PLE process before
        # load_model, so its weight load overlaps ours; READY is awaited after.
        self.worker.spawn_ple_offload()
        # Update process title now that parallel groups are initialized
        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )
        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.worker.elastic_ep_execute("load_model")
        else:
            self.worker.load_model()
        self.worker.wait_ple_offload_ready()

        scheduler_config = vllm_config.scheduler_config
        self.use_async_scheduling = scheduler_config.async_scheduling
        if self.use_async_scheduling:
            self.async_output_queue: queue.Queue = queue.Queue()
            self.async_output_copy_thread = Thread(
                target=self.async_output_busy_loop,
                daemon=True,
                name="WorkerAsyncOutputCopy",
            )
            self.async_output_copy_thread.start()

        # Set block size based on the attention backends
        current_platform.update_block_size_for_backend(vllm_config)

        # Initialize message queues after init_device() since multi-node setups
        # (nnodes_within_dp > 1) require distributed groups to be initialized
        self._init_message_queues(input_shm_handle, vllm_config)

        # Enable environment variable cache (e.g. assume no more
        # environment variable overrides after this point)
        enable_envs_cache()

    @staticmethod
    def make_worker_process(
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle,  # Receive SchedulerOutput
        shared_worker_lock: LockType,
        is_driver_worker: bool,
        inherited_fds: list[int] | None = None,
    ) -> UnreadyWorkerProcHandle:
        context = get_mp_context()
        start_method = context.get_start_method()
        if start_method not in ("fork", "spawn"):
            raise RuntimeError(
                "vLLM worker processes require the 'fork' or 'spawn' "
                f"multiprocessing start method (got {start_method!r})"
            )
        # Ready pipe to communicate readiness from child to parent
        ready_reader, ready_writer = context.Pipe(duplex=False)
        # Death pipe to let child detect parent process exit
        death_reader, death_writer = context.Pipe(duplex=False)
        # Fault pipe: the worker's fail-closed path writes one byte before
        # os._exit; the executor's monitor waits on it next to the sentinel.
        fault_reader, fault_writer = context.Pipe(duplex=False)
        # One shared byte: has this worker started / finished its shutdown?
        shutdown_state = context.RawValue("b", _SHUTDOWN_NOT_STARTED)
        if inherited_fds is not None:
            inherited_fds = inherited_fds.copy()
            inherited_fds.extend(
                (ready_reader.fileno(), death_writer.fileno(), fault_reader.fileno())
            )
        process_kwargs = {
            "expected_parent_pid": os.getpid(),
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "input_shm_handle": input_shm_handle,
            "ready_pipe": ready_writer,
            "death_pipe": death_reader,
            "fault_pipe": fault_writer,
            "shutdown_state": shutdown_state,
            "shared_worker_lock": shared_worker_lock,
            "is_driver_worker": is_driver_worker,
            # Have the worker close parent end of this worker's pipes too
            "inherited_fds": inherited_fds if inherited_fds is not None else [],
        }
        # Run EngineCore busy loop in background process.
        proc = context.Process(
            target=WorkerProc.worker_main,
            kwargs=process_kwargs,
            name=f"VllmWorker-{rank}",
            daemon=True,
        )

        # Apply NUMA binding if configured
        with numa_utils.configure_subprocess(
            vllm_config, local_rank, process_kind="worker"
        ):
            proc.start()

        # Close child ends of pipes here in the parent
        ready_writer.close()
        death_reader.close()
        fault_writer.close()
        # Keep death_writer open in parent - when parent exits,
        # death_reader in child will get EOFError
        return UnreadyWorkerProcHandle(
            proc, rank, ready_reader, death_writer, shutdown_state, fault_reader
        )

    @staticmethod
    def wait_for_response_handle_ready(
        handles: dict[str, Any], proc_handle: UnreadyWorkerProcHandle
    ) -> WorkerProcHandle:
        response_handle = handles["handle"]
        worker_response_mq: MessageQueue | None = None
        if len(response_handle.local_reader_ranks) > 0:
            worker_response_mq = MessageQueue.create_from_handle(response_handle, 0)
        peer_response_handles = handles["peer_response_handles"]
        peer_worker_response_mqs = [
            MessageQueue.create_from_handle(handle, -1)
            if handle.remote_subscribe_addr is not None
            else None
            for handle in peer_response_handles
        ]
        return WorkerProcHandle.from_unready_handle(
            proc_handle,
            worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
        )

    @staticmethod
    def wait_for_ready(
        unready_proc_handles: list[UnreadyWorkerProcHandle],
    ) -> list[WorkerProcHandle]:
        e = Exception(
            "WorkerProc initialization failed due to an exception in a "
            "background process. See stack trace for root cause."
        )

        pipes = {handle.ready_pipe: handle for handle in unready_proc_handles}
        ready_proc_handles: list[WorkerProcHandle | None] = [None] * len(
            unready_proc_handles
        )
        exit_waitables = _worker_exit_waitables(
            [h.proc for h in unready_proc_handles]
        )
        exits = {
            w: handle
            for (w, _, _), handle in zip(exit_waitables, unready_proc_handles)
        }
        faults = {
            handle.fault_reader: handle
            for handle in unready_proc_handles
            if getattr(handle, "fault_reader", None) is not None
        }
        try:
            while pipes:
                waiting: list[Any] = [*pipes.keys()]
                waiting += list(exits)
                waiting += list(faults)
                ready = multiprocessing.connection.wait(waiting)
                WorkerProc._receive_ready(
                    ready, pipes, exits, faults, ready_proc_handles, e
                )
        finally:
            for _, _, pidfd in exit_waitables:
                if pidfd is not None:
                    with suppress(OSError):
                        os.close(pidfd)

        return cast(list[WorkerProcHandle], ready_proc_handles)

    @staticmethod
    def _receive_ready(
        ready: list[Any],
        pipes: dict[Connection, UnreadyWorkerProcHandle],
        exits: dict[Any, UnreadyWorkerProcHandle],
        faults: dict[Any, UnreadyWorkerProcHandle],
        ready_proc_handles: list[WorkerProcHandle | None],
        e: Exception,
    ) -> None:
        # Ready pipes first: a READY sent before an exit or fault still counts.
        ordered = sorted(ready, key=lambda obj: 0 if obj in pipes else 1)
        for obj in ordered:
            if obj in pipes:
                pipe = obj
                try:
                    # Wait until the WorkerProc is ready.
                    unready_proc_handle = pipes.pop(pipe)
                    response: dict[str, Any] = pipe.recv()
                    if response["status"] != "READY":
                        raise e

                    idx = unready_proc_handle.rank % len(ready_proc_handles)
                    ready_proc_handles[idx] = (
                        WorkerProc.wait_for_response_handle_ready(
                            response, unready_proc_handle
                        )
                    )
                except EOFError:
                    e.__suppress_context__ = True
                    raise e from None
                finally:
                    # Close connection.
                    pipe.close()
                continue
            handle = exits.get(obj) if obj in exits else faults.get(obj)
            if handle is None:
                continue
            pending = handle.ready_pipe in pipes
            if pending and handle.ready_pipe.poll(0):
                continue  # its READY is queued: read it next round
            phase = (
                "before READY"
                if pending
                else "after READY, while other workers were initializing"
            )
            if obj in exits:
                logger.error(
                    "Worker proc %s exited (code %s) %s",
                    handle.proc.name,
                    handle.proc.exitcode,
                    phase,
                )
                raise e
            try:
                data = os.read(obj.fileno(), 1)
            except OSError:
                data = b""
            if data:
                logger.error(
                    "Worker proc %s reported a fatal fault (fail-closed) %s",
                    handle.proc.name,
                    phase,
                )
                raise e
            # EOF on the fault pipe is not a fault; its exit follows.
            del faults[obj]

    def shutdown(self, *, destroy_distributed: bool = True):
        if not destroy_distributed:
            ple_worker = sys.modules.get("vllm.v1.ple_offload.worker")
            if ple_worker is not None:
                ple_worker.mark_process_exit_imminent()
        if self.rpc_broadcast_mq is not None:
            self.rpc_broadcast_mq.shutdown()
        if self.worker_response_mq is not None:
            self.worker_response_mq.shutdown()
        self.worker.shutdown()
        self.rpc_broadcast_mq = None
        self.worker_response_mq = None
        if destroy_distributed:
            destroy_model_parallel()
            destroy_distributed_environment()

    def monitor_death_pipe(self, death_pipe, shutdown_requested: threading.Event):
        if death_pipe is None:
            return

        def death_pipe_monitor(queues_to_shutdown: list[MessageQueue]):
            try:
                # This will block until parent process exits (pipe closes)
                death_pipe.recv()
            except EOFError:
                logger.info_once("Parent process exited, terminating worker queues")
                get_watch_dog().handle_failure("shutdown")
                shutdown_requested.set()
                for mq in queues_to_shutdown:
                    if mq is not None:
                        mq.shutdown()
            except Exception as e:
                logger.warning("Death monitoring error: %s", e)

        # Pass queue references directly to avoid gc issues if passing self
        Thread(
            target=death_pipe_monitor,
            args=([self.rpc_broadcast_mq, self.worker_response_mq],),
            daemon=True,
            name="DeathPipeMonitor",
        ).start()

    @staticmethod
    def worker_main(*args, **kwargs):
        """Worker initialization and execution loops.
        This runs a background process"""
        if logging_config := getattr(kwargs["vllm_config"], "logging_config", None):
            configure_logging(logging_config)

        expected_parent_pid = kwargs.pop("expected_parent_pid")
        _install_worker_parent_death_signal(expected_parent_pid)

        # Signal handler used for graceful termination.
        # SystemExit exception is only raised once to allow this and worker
        # processes to terminate without error
        shutdown_requested = threading.Event()

        def signal_handler(signum, frame):
            nonlocal shutdown_requested
            if not shutdown_requested.is_set():
                shutdown_requested.set()
                logger.debug(
                    "WorkerProc handling signal %d, raising SystemExit", signum
                )
                if signum == signal.SIGTERM:
                    get_watch_dog().handle_failure(signal.Signals(signum).name)
                raise SystemExit()

        # Either SIGTERM or SIGINT will terminate the worker
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        # Publish the logical-to-physical mapping early so topology helpers
        # work before init_device (needed by set_worker_net_device below).
        vllm_config = kwargs["vllm_config"]
        assigned_physical_gpu_ids = (
            vllm_config.parallel_config.assigned_physical_gpu_ids
        )
        if assigned_physical_gpu_ids is not None:
            from vllm.platforms.interface import set_assigned_physical_gpu_ids

            set_assigned_physical_gpu_ids(assigned_physical_gpu_ids)

        # Set net device env vars for the worker if VLLM_GPU_NIC_PCIE_MAPPING is set
        set_worker_net_device(kwargs.get("local_rank", 0), kwargs["vllm_config"])

        worker = None
        orderly_shutdown = False
        busy_loop_failed = False
        ready_writer = kwargs.pop("ready_pipe")
        death_pipe = kwargs.pop("death_pipe", None)
        fault_pipe = kwargs.pop("fault_pipe", None)
        if fault_pipe is not None:
            set_fatal_notify_fd(fault_pipe.fileno())
        shutdown_state = kwargs.pop("shutdown_state", None)

        def mark_shutdown(value: int) -> None:
            if shutdown_state is not None:
                shutdown_state.value = value

        # Close inherited pipes from parent (incl. other worker pipes)
        # Explicitly passing in existing pipes and closing them makes the pipe
        # behave when using fork. Otherwise, a hidden reference to the pipes
        # exist in the child process and prevents EOF closure.
        for fd in kwargs.pop("inherited_fds", []):
            try:
                os.close(fd)
            except Exception as e:
                logger.warning("Error closing inherited connection: %s: %s", type(e), e)
        # Before anything below can fork+exec a helper (torch_shm_manager).
        _make_inherited_pipes_close_on_exec()

        try:
            # Initialize tracer
            rank = kwargs.get("rank", 0)
            maybe_init_worker_tracer(
                instrumenting_module_name="vllm.worker",
                process_kind="worker",
                process_name=f"Worker_{rank}",
            )

            worker = WorkerProc(*args, **kwargs)
            assert worker.worker_response_mq is not None
            if kwargs["vllm_config"].parallel_config.numa_bind:
                numa_utils.log_current_affinity_state(f"Worker_{worker.rank}")

            worker.monitor_death_pipe(death_pipe, shutdown_requested)

            # Send READY once we know everything is loaded
            ready_writer.send(
                {
                    "status": WorkerProc.READY_STR,
                    "handle": worker.worker_response_mq.export_handle(),
                    "peer_response_handles": worker.peer_response_handles,
                }
            )

            # Ensure message queues are ready. Will deadlock if re-ordered.
            # Must be kept consistent with the Executor
            if worker.rpc_broadcast_mq is not None:
                worker.rpc_broadcast_mq.wait_until_ready()
            worker.worker_response_mq.wait_until_ready()
            ready_writer.close()
            ready_writer = None

            start_watch_dog(f"worker_{rank}", vllm_config.watchdog_config, logger)
            worker.worker_busy_loop()

        except Exception as e:
            # NOTE: if an Exception arises in busy_loop, we send
            # a FAILURE message over the MQ RPC to notify the Executor,
            # which triggers system shutdown.
            # TODO(rob): handle case where the MQ itself breaks.

            if ready_writer is not None:
                logger.exception("WorkerProc failed to start.")
            elif isinstance(e, WorkerShutdownRequested) and (
                shutdown_requested.is_set()
            ):
                # The busy loop left BECAUSE of the shutdown request (its
                # dequeue was cancelled), not because something failed.
                logger.debug_once(
                    "[shutdown] WorkerProc: exiting after shutdown request"
                )
                orderly_shutdown = True
            else:
                # A real failure, whether or not a shutdown request is pending
                # (yet): full teardown, then a non-zero exit.
                if shutdown_requested.is_set():
                    logger.exception("WorkerProc failed during shutdown.")
                else:
                    logger.exception("WorkerProc failed.")
                busy_loop_failed = True

            # The parent sends a SIGTERM to all worker processes if
            # any worker dies. Set this value so we don't re-throw
            # SystemExit() to avoid zmq exceptions in __del__.
            shutdown_requested.set()

        except SystemExit as e:
            # SystemExit is raised on SIGTERM or SIGKILL, which usually indicates that
            # the graceful shutdown process did not succeed
            if shutdown_requested.is_set():
                logger.debug_once(
                    "[shutdown] WorkerProc: terminated by shutdown signal"
                )
                orderly_shutdown = ready_writer is None
            else:
                logger.warning("WorkerProc was terminated")
            # SystemExit must never be ignored
            raise e

        finally:
            if ready_writer is not None:
                ready_writer.close()
            if death_pipe is not None:
                death_pipe.close()
            try:
                # Clean up once worker exits busy loop
                if worker is not None:
                    # Tells the executor's ladder this rank is draining, not parked
                    # in a collective (see _ensure_worker_termination).
                    mark_shutdown(_SHUTDOWN_STARTED)
                    if orderly_shutdown:
                        exit_code = 0
                        try:
                            worker.shutdown(destroy_distributed=False)
                        except BaseException:
                            logger.exception("WorkerProc shutdown failed")
                            exit_code = 1
                        mark_shutdown(_SHUTDOWN_DONE)
                        _exit_worker_process(exit_code)
                    worker.shutdown()
                    mark_shutdown(_SHUTDOWN_DONE)
                    if busy_loop_failed:
                        sys.exit(1)
            finally:
                if fault_pipe is not None:
                    set_fatal_notify_fd(None)
                    fault_pipe.close()

    _PLE_STEP_RPC_METHODS = frozenset(
        {"execute_model", "sample_tokens", "execute_dummy_batch"}
    )

    class ResponseStatus(Enum):
        SUCCESS = auto()
        FAILURE = auto()
        FAILURE_WITH_KV_OUTPUT = auto()

    def _fail_ple_rpc_if_pending(self, where: str, error: BaseException) -> None:
        """Fail closed if RPC recovery would abandon queued PLE GPU work."""
        owners = (self.worker, getattr(self.worker, "worker", None))
        for owner in owners:
            if owner is None:
                continue
            runner = getattr(owner, "model_runner", None)
            connector = getattr(runner, "_ple_offload_connector", None)
            if connector is None:
                continue
            try:
                pending = connector.has_pending_completions
            except BaseException as state_error:
                connector._fail_closed(f"{where}:pending-state", state_error)
            if pending:
                connector._fail_closed(where, error)
            return

    def enqueue_output(self, output: Any):
        """Prepares output from the worker and enqueues it to the
        worker_response_mq. If the output is an Exception, it is
        converted to a FAILURE response.
        """
        if isinstance(output, AsyncModelRunnerOutput):
            try:
                output = output.get_output()
            except Exception as e:
                logger.exception("Error getting async model runner output")
                # Mark caches on a CUDA fault
                compile_cache_guard.record_fault(e, "worker-async-output")
                self._fail_ple_rpc_if_pending("async-output-copy", e)
                kv_connector_output = output.get_kv_connector_output()
                if (
                    kv_connector_output is not None
                    and not kv_connector_output.is_empty()
                ):
                    output = ExceptionWithKVConnectorOutput(str(e), kv_connector_output)
                else:
                    output = e

        if isinstance(output, ExceptionWithKVConnectorOutput):
            result: tuple[WorkerProc.ResponseStatus, Any] = (
                WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT,
                output.kv_connector_output,
            )
        elif isinstance(output, Exception):
            result = (WorkerProc.ResponseStatus.FAILURE, str(output))
        else:
            result = (WorkerProc.ResponseStatus.SUCCESS, output)
        if (response_mq := self.worker_response_mq) is not None:
            response_mq.enqueue(result)

    def handle_output(self, output: Any):
        """Handles output from the worker. If async scheduling is enabled,
        it is passed to the async_output_busy_loop thread. Otherwise, it is
        enqueued directly to the worker_response_mq.
        """
        if self.use_async_scheduling:
            self.async_output_queue.put(output)
        else:
            self.enqueue_output(output)

    def async_output_busy_loop(self):
        """Entrypoint for the thread which handles outputs asynchronously."""
        # set device to the worker device for the thread.
        # a thread will not inherit the context of the main thread.
        # when calling any cuda runtime functions, it will implicitly
        # create a new cuda context on device 0, consuming extra memory.
        # here we set the device to the worker device for the thread,
        # enforcing the context to be the same as the main thread.
        from vllm.platforms import current_platform

        if hasattr(self.worker, "device"):
            current_platform.set_device(self.worker.device)

        while True:
            output = self.async_output_queue.get()
            self.enqueue_output(output)

    def worker_busy_loop(self):
        """Main busy loop for Multiprocessing Workers."""
        rpc_mq = self.rpc_broadcast_mq
        watch_dog = get_watch_dog()
        assert rpc_mq is not None
        while True:
            # Poll for finished KV transfers until the next RPC arrives.
            while (poll_time := self.worker.next_kv_transfer_poll_time()) is not None:
                rpc_mq.spin_until_readable((), poll_time)
                if rpc_mq.shutting_down or rpc_mq.readable():
                    break
                watch_dog.feed()
                self.worker.poll_kv_transfers()
            # RPC payload released before the next
            # dequeue
            # No local holds the request across the next dequeue: its payload
            # must be released first (test_multiproc_executor). The upstream
            # #55700 stack-dump watchdog is paused while idle on the queue.
            with watch_dog.disable():
                # Dequeue through the
                # shutdown-aware helper
                rpc_request = self._dequeue_worker_rpc(rpc_mq)
            self._execute_worker_rpc(rpc_request)
            del rpc_request

    # A cancelled queue on shutdown ends the worker
    # quietly
    @staticmethod
    def _dequeue_worker_rpc(mq: MessageQueue):
        try:
            return mq.dequeue(indefinite=True)
        except RuntimeError as e:
            if getattr(mq, "shutting_down", False) and str(e) == "cancelled":
                raise WorkerShutdownRequested("RPC broadcast queue shut down") from e
            raise

    def _execute_worker_rpc(
        self,
        rpc_request: tuple[str | bytes, tuple[Any, ...], dict[str, Any], int | None],
    ) -> None:
        """Execute one RPC in a separate frame from the dequeue loop."""
        method, args, kwargs, output_rank = rpc_request
        try:
            if isinstance(method, str):
                func = getattr(self.worker, method)
            elif isinstance(method, bytes):
                func = partial(cloudpickle.loads(method), self.worker)

            watchdog = get_watch_dog()
            watchdog.feed()
            output = func(*args, **kwargs)
            # Feed again: the RPC itself may run close to the watchdog
            # timeout, so the pre-call feed can go stale while the result
            # is serialized/enqueued in handle_output().
            watchdog.feed()

            if output_rank is None or self.rank == output_rank:
                self.handle_output(output)
        except Exception as e:
            # Mark caches on a CUDA fault
            compile_cache_guard.record_fault(e, f"worker-rpc:{method}")
            # Only RPCs that run a forward can abandon queued PLE GPU work;
            # any other failed RPC (reload_weights, ...) is a normal error reply.
            if method in self._PLE_STEP_RPC_METHODS:
                self._fail_ple_rpc_if_pending(f"worker-rpc:{method}", e)
            # Notes have been introduced in python 3.11
            if hasattr(e, "add_note"):
                e.add_note(traceback.format_exc())
            logger.exception("WorkerProc hit an exception.")
            # enqueue_output converts the exception to a FAILURE response
            # containing its string representation before transport.
            if output_rank is None or self.rank == output_rank:
                self.handle_output(e)

    @staticmethod
    def setup_proc_title_and_log_prefix(enable_ep: bool) -> None:
        # Check if parallel groups are initialized first
        if not model_parallel_is_initialized():
            # Parallel groups not yet initialized, use default process name
            set_process_title(name="Worker")
            decorate_logs("Worker")
            return

        dp_size = get_dp_group().world_size
        dp_rank = get_dp_group().rank_in_group
        pp_size = get_pp_group().world_size
        pp_rank = get_pp_group().rank_in_group
        pcp_size = get_pcp_group().world_size
        pcp_rank = get_pcp_group().rank_in_group
        tp_size = get_tp_group().world_size
        tp_rank = get_tp_group().rank_in_group
        dcp_size = get_dcp_group().world_size
        dcp_rank = get_dcp_group().rank_in_group
        process_name = "Worker"
        if dp_size > 1:
            process_name += f"_DP{dp_rank}"
        if pp_size > 1:
            process_name += f"_PP{pp_rank}"
        if pcp_size > 1:
            process_name += f"_PCP{pcp_rank}"
        if tp_size > 1:
            process_name += f"_TP{tp_rank}"
        if dcp_size > 1:
            process_name += f"_DCP{dcp_rank}"
        if enable_ep:
            ep_rank = get_ep_group().rank_in_group
            process_name += f"_EP{ep_rank}"
        set_process_title(name=process_name)
        decorate_logs(process_name)


def set_multiprocessing_worker_envs(local_world_size: int = 1):
    """Set up environment variables that should be used when there are workers
    in a multiprocessing environment. This should be called by the parent
    process before worker processes are created"""
    _maybe_force_spawn()

    if current_platform.is_cpu() or "OMP_NUM_THREADS" in os.environ:
        return

    # Choose the workers' thread count here, before they start, since a worker
    # must not set its own: `torch.set_num_threads()` spawns the thread pool
    # eagerly, and doing that part way through a worker's startup either races
    # the dlopen of shared objects or, in a forked worker, deadlocks (libgomp
    # is not fork-safe).
    num_threads = startup_omp_num_threads(local_world_size)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ[OMP_NUM_THREADS_SET_BY_VLLM] = "1"

    # A spawned worker picks the count up from the environment when it imports
    # torch. A forked worker instead inherits it from this process, so set it
    # here too. This is safe as long as we don't *use* the pool before forking:
    # a forked child whose parent had run a parallel region deadlocks, whereas
    # one whose parent merely sized the pool does not.
    torch.set_num_threads(num_threads)
    logger.debug(
        "Set OMP_NUM_THREADS=%d for %d worker process(es).",
        num_threads,
        local_world_size,
    )
