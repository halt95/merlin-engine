# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Debug-only raw-byte verification. Never called from a captured forward.

The immutable digest belongs to the stored host row and its unit owners, not
to the reusable GPU block id. Shared rows need one digest per rank. Row leases
cover hashing, DMA and verification; replacing a row replaces its digest.
"""
from dataclasses import dataclass
from hashlib import sha256

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class RowDigest:
    epoch: int
    group: int
    units: tuple[int, ...]
    store_event: int
    digest: str


class RestoreVerifier:
    def __init__(self, gpu, host, rank):
        self.gpu, self.host, self.rank = gpu, host, rank
        # Bounded by the host arena, including rows retired with their units.
        self.rows: dict[int, RowDigest] = {}

    @staticmethod
    def digest(caches, block):
        value = sha256()
        # These are the exact raw, block-strided regions used by DMA. Hash all
        # bytes, including packed scales and padding; never dequantize.
        for name, cache in sorted(caches.items()):
            tag = name.encode("utf-8")
            raw = cache[block].detach().contiguous().cpu().numpy().tobytes()
            value.update(len(tag).to_bytes(8, "little"))
            value.update(tag)
            value.update(len(raw).to_bytes(8, "little"))
            value.update(raw)
        return value.hexdigest()

    def transfer(self, epoch, event, is_store, labels):
        return VerifyTransfer(self, epoch, event, is_store, tuple(labels))


class VerifyTransfer:
    def __init__(self, owner, epoch, event, is_store, labels):
        self.owner, self.epoch, self.event = owner, epoch, event
        self.is_store, self.labels = is_store, labels
        self.expected = ()

    def before(self, src, dst):
        if len(src) != len(dst) or len(src) != len(self.labels):
            raise RuntimeError("KV verify transfer has incomplete labels")
        if self.is_store:
            self.expected = tuple(
                RowDigest(self.epoch, group, units, self.event,
                          self.owner.digest(self.owner.gpu, block))
                for block, (group, units) in zip(src, self.labels)
            )
        else:
            expected = []
            for block, (group, _units) in zip(src, self.labels):
                saved = self.owner.rows.get(block)
                if saved is None or (saved.epoch, saved.group) != (self.epoch, group):
                    raise RuntimeError(
                        f"KV verify missing baseline rank={self.owner.rank} "
                        f"epoch={self.epoch} event={self.event} group={group} row={block}"
                    )
                expected.append(saved)
            self.expected = tuple(expected)

    def after(self, src, dst):
        caches = self.owner.host if self.is_store else self.owner.gpu
        for source, dest, saved, label in zip(src, dst, self.expected, self.labels):
            actual = self.owner.digest(caches, dest)
            equal = saved.digest == actual
            if not self.is_store or not equal:
                logger.info(
                    "KV verify: rank=%s epoch=%d event=%d group=%d units=%s "
                    "host_row=%d store_event=%d expected=%s actual=%s equal=%s",
                    self.owner.rank, self.epoch, self.event, saved.group,
                    label[1], dest if self.is_store else source, saved.store_event,
                    saved.digest, actual, equal,
                )
            if not equal:
                raise RuntimeError("KV restored bytes differ from store-time GPU bytes")
        if self.is_store:
            # Publish only after the entire D2H transfer passed. A failed or
            # partial copy must never install a baseline for reusable rows.
            self.owner.rows.update(zip(dst, self.expected))
