# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""PLE pull transport: which multi-node layouts a PLE-owning rank may use.

Port of GitHub PR #15 (halt95/merlin-engine) by @bakiburakogun. Kept
here, not in vllm/v1/worker/gpu_worker.py, so the upstream file carries one
marked hook line.
"""


def ple_pull_node_refusals(parallel_config, rank: int) -> list[str]:
    """Reasons the PLE pull transport refuses this rank's node layout.

    The PLE CPU worker is spawned from global rank 0 and its pullers register
    over a local IPC socket, shared memory and CUDA IPC, so every PLE-owning
    rank has to be on node 0. With the mp backend a node holds a contiguous
    block of ranks. Only PLE-owning ranks reach this check (_has_ple_layers
    follows the PP split), so a layout whose PLE stage is stage 0 passes; TP
    across nodes does not. ``rank`` is the rank inside one DP replica, and
    nnodes counts every DP replica's nodes, so the node-0 rule holds for DP=1
    only. Multi-node DP>1 stays refused (untested).
    """
    nnodes = parallel_config.nnodes
    if nnodes == 1:
        return []
    if parallel_config.data_parallel_size != 1:
        return [f"nnodes={nnodes} with DP={parallel_config.data_parallel_size}"]
    local_world_size = parallel_config.world_size // nnodes
    if rank >= local_world_size:
        return [f"nnodes={nnodes} with PLE-owning rank {rank} outside node 0"]
    return []
