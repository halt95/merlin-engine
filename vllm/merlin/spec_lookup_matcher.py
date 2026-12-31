# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pure-Python incremental per-request suffix matcher.

Zero torch/numpy/vllm imports so both config/worker code and standalone
pure-Python timing scripts can use the exact production matcher directly.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_LOOKUP_MIN_N: int = 4
DEFAULT_LOOKUP_MAX_N: int = 16


@dataclass(frozen=True, slots=True)
class LookupMatch:
    """Result of one per-request suffix lookup."""

    matched: bool
    match_len: int
    match_pos: int
    valid_len: int
    tokens: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ExtendedMatch:
    """Committed-history match with an extended continuation window.

    Used under async scheduling when the current step's sampled tokens are
    still in flight on the GPU: the GPU verifies the committed prefix of
    ``cont_tokens`` and shifts by the actual step count without a stream sync.
    """

    match_len: int
    match_pos: int
    cont_tokens: tuple[int, ...]


class IncrementalSuffixIndex:
    """Per-request O(1)-amortized incremental longest-suffix index.

    Maintains a three-tier hash index over committed tokens only:
    - Tier 0 (``min_n``, default 4): bounded recent postings (64).
    - Tier 1 (``2 * min_n``, default 8): bounded recent postings (32).
    - Tier 2 (``max_n``, default 16): bounded recent postings (8).

    For the default (4, 8, 16) tiers, 8-gram and 16-gram keys combine cached
    4-gram/8-gram keys from tiny fixed-size rings so ``extend()`` never slices
    the token list or allocates 8/16-element tuples. Every indexed position
    ``p`` satisfies ``p < len(tokens)`` and has a valid non-excluded
    continuation token ``tokens[p]``, so queries never self-match and never
    scan the full history.
    """

    __slots__ = (
        "min_n",
        "max_n",
        "excluded_token_ids",
        "_has_excluded",
        "keep_place",
        "kept_place",
        "_copy_distance",
        "_mid_n",
        "_long_n",
        "_fast_4_8_16",
        "_max_postings_min",
        "_max_postings_mid",
        "_max_postings_long",
        "tokens",
        "_valid_run",
        "_ring_k4",
        "_ring_k8",
        "_pos_min",
        "_pos_mid",
        "_pos_long",
    )

    def __init__(
        self,
        *,
        min_n: int = DEFAULT_LOOKUP_MIN_N,
        max_n: int = DEFAULT_LOOKUP_MAX_N,
        excluded_token_ids: frozenset[int] = frozenset(),
        keep_place: bool = False,
        max_postings_min: int = 64,
        max_postings_mid: int = 32,
        max_postings_long: int = 8,
    ) -> None:
        if min_n < 1:
            raise ValueError(f"min_n must be >= 1, got {min_n}")
        if max_n < min_n:
            raise ValueError(f"max_n ({max_n}) must be >= min_n ({min_n})")
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.excluded_token_ids = frozenset(excluded_token_ids)
        self._has_excluded = bool(self.excluded_token_ids)
        self.keep_place = bool(keep_place)
        # True iff the last match stayed on the place being copied instead of the newest one.
        self.kept_place: bool = False
        # Tokens between the end of the text and the place the last match copies from.
        self._copy_distance: int = 0
        self._mid_n = self.min_n * 2 if self.max_n >= self.min_n * 2 else 0
        self._long_n = self.max_n if self.max_n > self.min_n else 0
        self._fast_4_8_16 = (
            self.min_n == 4 and self._mid_n == 8 and self._long_n == 16
        )
        self._max_postings_min = int(max_postings_min)
        self._max_postings_mid = int(max_postings_mid)
        self._max_postings_long = int(max_postings_long)

        self.tokens: list[int] = []
        self._valid_run: int = 0
        self._ring_k4: list[int] = [0] * 8
        self._ring_k8: list[int] = [0] * 16
        self._pos_min: dict[int, int | deque[int]] = {}
        self._pos_mid: dict[int, int | deque[int]] = {}
        self._pos_long: dict[int, int | deque[int]] = {}

    def __len__(self) -> int:
        return len(self.tokens)

    def _is_valid_token(self, tok: int) -> bool:
        return tok >= 0 and (
            not self._has_excluded or tok not in self.excluded_token_ids
        )

    def last_valid_token(self, fallback: int = 0) -> int:
        if self.tokens:
            last = self.tokens[-1]
            if self._is_valid_token(last):
                return last
        return fallback

    def extend(self, new_tokens: Sequence[int]) -> None:
        """Append newly committed tokens and index only the new positions."""
        if not new_tokens:
            return
        toks = self.tokens
        start_p = len(toks)
        toks.extend(int(t) for t in new_tokens)
        end_p = len(toks)

        pos_min = self._pos_min
        pos_mid = self._pos_mid
        pos_long = self._pos_long
        cap_min = self._max_postings_min
        cap_mid = self._max_postings_mid
        cap_long = self._max_postings_long
        excluded = self.excluded_token_ids
        has_excluded = self._has_excluded
        valid_run = self._valid_run

        if self._fast_4_8_16:
            ring_k4 = self._ring_k4
            ring_k8 = self._ring_k8
            if not has_excluded:
                for p in range(start_p, end_p):
                    tok = toks[p]
                    if tok >= 0:
                        if valid_run >= 4:
                            k4 = hash(
                                (toks[p - 4], toks[p - 3], toks[p - 2], toks[p - 1])
                            )
                            ring_k4[p & 7] = k4
                            cur = pos_min.get(k4)
                            if cur is None:
                                pos_min[k4] = p
                            elif isinstance(cur, int):
                                pos_min[k4] = deque((cur, p), maxlen=cap_min)
                            else:
                                cur.append(p)
                            if valid_run >= 8:
                                k8 = hash((ring_k4[(p - 4) & 7], k4))
                                ring_k8[p & 15] = k8
                                cur_m = pos_mid.get(k8)
                                if cur_m is None:
                                    pos_mid[k8] = p
                                elif isinstance(cur_m, int):
                                    pos_mid[k8] = deque((cur_m, p), maxlen=cap_mid)
                                else:
                                    cur_m.append(p)
                                if valid_run >= 16:
                                    k16 = hash((ring_k8[(p - 8) & 15], k8))
                                    cur_l = pos_long.get(k16)
                                    if cur_l is None:
                                        pos_long[k16] = p
                                    elif isinstance(cur_l, int):
                                        pos_long[k16] = deque(
                                            (cur_l, p), maxlen=cap_long
                                        )
                                    else:
                                        cur_l.append(p)
                        valid_run += 1
                    else:
                        valid_run = 0
            else:
                for p in range(start_p, end_p):
                    tok = toks[p]
                    if tok >= 0 and tok not in excluded:
                        if valid_run >= 4:
                            k4 = hash(
                                (toks[p - 4], toks[p - 3], toks[p - 2], toks[p - 1])
                            )
                            ring_k4[p & 7] = k4
                            cur = pos_min.get(k4)
                            if cur is None:
                                pos_min[k4] = p
                            elif isinstance(cur, int):
                                pos_min[k4] = deque((cur, p), maxlen=cap_min)
                            else:
                                cur.append(p)
                            if valid_run >= 8:
                                k8 = hash((ring_k4[(p - 4) & 7], k4))
                                ring_k8[p & 15] = k8
                                cur_m = pos_mid.get(k8)
                                if cur_m is None:
                                    pos_mid[k8] = p
                                elif isinstance(cur_m, int):
                                    pos_mid[k8] = deque((cur_m, p), maxlen=cap_mid)
                                else:
                                    cur_m.append(p)
                                if valid_run >= 16:
                                    k16 = hash((ring_k8[(p - 8) & 15], k8))
                                    cur_l = pos_long.get(k16)
                                    if cur_l is None:
                                        pos_long[k16] = p
                                    elif isinstance(cur_l, int):
                                        pos_long[k16] = deque(
                                            (cur_l, p), maxlen=cap_long
                                        )
                                    else:
                                        cur_l.append(p)
                        valid_run += 1
                    else:
                        valid_run = 0
        else:
            min_n = self.min_n
            mid_n = self._mid_n
            long_n = self._long_n
            for p in range(start_p, end_p):
                tok = toks[p]
                tok_ok = tok >= 0 and (not has_excluded or tok not in excluded)
                if tok_ok and valid_run >= min_n:
                    k_min = hash(tuple(toks[p - min_n : p]))
                    cur = pos_min.get(k_min)
                    if cur is None:
                        pos_min[k_min] = p
                    elif isinstance(cur, int):
                        pos_min[k_min] = deque((cur, p), maxlen=cap_min)
                    else:
                        cur.append(p)
                    if mid_n and valid_run >= mid_n:
                        k_mid = hash(tuple(toks[p - mid_n : p]))
                        cur_m = pos_mid.get(k_mid)
                        if cur_m is None:
                            pos_mid[k_mid] = p
                        elif isinstance(cur_m, int):
                            pos_mid[k_mid] = deque((cur_m, p), maxlen=cap_mid)
                        else:
                            cur_m.append(p)
                    if long_n and valid_run >= long_n:
                        k_long = hash(tuple(toks[p - long_n : p]))
                        cur_l = pos_long.get(k_long)
                        if cur_l is None:
                            pos_long[k_long] = p
                        elif isinstance(cur_l, int):
                            pos_long[k_long] = deque((cur_l, p), maxlen=cap_long)
                        else:
                            cur_l.append(p)
                valid_run = valid_run + 1 if tok_ok else 0

        self._valid_run = valid_run

    def _find_best_match(self) -> tuple[int, int] | None:
        """Return ``(match_len, end_pos)`` of the longest rightmost suffix match."""
        toks = self.tokens
        length = len(toks)
        min_n = self.min_n
        allowed_max_n = min(self.max_n, self._valid_run, length - 1)
        if allowed_max_n < min_n:
            return None

        if self._fast_4_8_16:
            k4_0 = hash(
                (toks[length - 4], toks[length - 3], toks[length - 2], toks[length - 1])
            )
            k8_0: int | None = None
            if allowed_max_n >= 8:
                k4_1 = hash(
                    (
                        toks[length - 8],
                        toks[length - 7],
                        toks[length - 6],
                        toks[length - 5],
                    )
                )
                k8_0 = hash((k4_1, k4_0))
            if allowed_max_n >= 16:
                k4_2 = hash(
                    (
                        toks[length - 12],
                        toks[length - 11],
                        toks[length - 10],
                        toks[length - 9],
                    )
                )
                k4_3 = hash(
                    (
                        toks[length - 16],
                        toks[length - 15],
                        toks[length - 14],
                        toks[length - 13],
                    )
                )
                k16_0 = hash((hash((k4_3, k4_2)), k8_0))
                cur_l = self._pos_long.get(k16_0)
                if cur_l is not None:
                    suf_long = toks[length - 16 : length]
                    if isinstance(cur_l, int):
                        if cur_l >= 16 and toks[cur_l - 16 : cur_l] == suf_long:
                            return 16, cur_l
                    else:
                        for cand in reversed(cur_l):
                            if cand >= 16 and toks[cand - 16 : cand] == suf_long:
                                return 16, cand
            if k8_0 is not None:
                cur_m = self._pos_mid.get(k8_0)
                if cur_m is not None:
                    suf_mid = toks[length - 8 : length]
                    best_len = 0
                    best_end = -1
                    cands = (cur_m,) if isinstance(cur_m, int) else reversed(cur_m)
                    for cand in cands:
                        if cand < 8 or toks[cand - 8 : cand] != suf_mid:
                            continue
                        mlen = 8
                        max_ext = allowed_max_n if cand >= allowed_max_n else cand
                        while (
                            mlen < max_ext
                            and toks[cand - 1 - mlen] == toks[length - 1 - mlen]
                        ):
                            mlen += 1
                        if mlen > best_len:
                            best_len = mlen
                            best_end = cand
                            if best_len == allowed_max_n:
                                break
                    if best_len >= 8:
                        return best_len, best_end
            cur_s = self._pos_min.get(k4_0)
            if cur_s is None:
                return None
            suf_min = toks[length - 4 : length]
            best_len = 0
            best_end = -1
            cands = (cur_s,) if isinstance(cur_s, int) else reversed(cur_s)
            for cand in cands:
                if cand < 4 or toks[cand - 4 : cand] != suf_min:
                    continue
                mlen = 4
                max_ext = allowed_max_n if cand >= allowed_max_n else cand
                while (
                    mlen < max_ext
                    and toks[cand - 1 - mlen] == toks[length - 1 - mlen]
                ):
                    mlen += 1
                if mlen > best_len:
                    best_len = mlen
                    best_end = cand
                    if best_len == allowed_max_n:
                        break
            return (best_len, best_end) if best_len >= 4 else None

        long_n = self._long_n
        if long_n and allowed_max_n >= long_n:
            suf_long = toks[length - long_n : length]
            cur_l = self._pos_long.get(hash(tuple(suf_long)))
            if cur_l is not None:
                if isinstance(cur_l, int):
                    if cur_l >= long_n and toks[cur_l - long_n : cur_l] == suf_long:
                        return long_n, cur_l
                else:
                    for cand in reversed(cur_l):
                        if (
                            cand >= long_n
                            and toks[cand - long_n : cand] == suf_long
                        ):
                            return long_n, cand

        mid_n = self._mid_n
        if mid_n and allowed_max_n >= mid_n:
            suf_mid = toks[length - mid_n : length]
            cur_m = self._pos_mid.get(hash(tuple(suf_mid)))
            if cur_m is not None:
                best_len = 0
                best_end = -1
                cands = (cur_m,) if isinstance(cur_m, int) else reversed(cur_m)
                for cand in cands:
                    if cand < mid_n or toks[cand - mid_n : cand] != suf_mid:
                        continue
                    mlen = mid_n
                    max_ext = allowed_max_n if cand >= allowed_max_n else cand
                    while (
                        mlen < max_ext
                        and toks[cand - 1 - mlen] == toks[length - 1 - mlen]
                    ):
                        mlen += 1
                    if mlen > best_len:
                        best_len = mlen
                        best_end = cand
                        if best_len == allowed_max_n:
                            break
                if best_len >= mid_n:
                    return best_len, best_end

        k_min = hash(tuple(toks[length - min_n : length]))
        cur_s = self._pos_min.get(k_min)
        if cur_s is None:
            return None
        suf_min = toks[length - min_n : length]
        best_len = 0
        best_end = -1
        cands = (cur_s,) if isinstance(cur_s, int) else reversed(cur_s)
        for cand in cands:
            if cand < min_n or toks[cand - min_n : cand] != suf_min:
                continue
            mlen = min_n
            max_ext = allowed_max_n if cand >= allowed_max_n else cand
            while (
                mlen < max_ext
                and toks[cand - 1 - mlen] == toks[length - 1 - mlen]
            ):
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_end = cand
                if best_len == allowed_max_n:
                    break
        if best_len >= min_n:
            return best_len, best_end
        return None

    def _find_match(self) -> tuple[int, int] | None:
        """``_find_best_match``, staying on the place being copied (``keep_place``).

        Text that repeats (records that begin alike, recurring lines) has several
        places with an equally long match, and the newest one is often not the one
        the request is copying. The place the last match copied from moves on with
        the text, so it stays at a fixed distance from the end. It is used instead
        of the newest place only when it matches at least as many tokens and its
        next token may be copied, so a match never gets shorter. The state follows
        from the committed tokens and the matches made on them, which are the same
        on every tensor-parallel rank.
        """
        found = self._find_best_match()
        self.kept_place = False
        if not self.keep_place or found is None:
            return found
        toks = self.tokens
        length = len(toks)
        match_len, end_pos = found
        kept = length - self._copy_distance
        if (
            kept != end_pos
            and match_len <= kept < length
            and toks[kept - match_len : kept] == toks[length - match_len :]
            and self._is_valid_token(toks[kept])
        ):
            end_pos = kept
            self.kept_place = True
        self._copy_distance = length - end_pos
        return match_len, end_pos

    def _extract_continuation(self, end_pos: int, max_len: int) -> list[int]:
        toks = self.tokens
        max_end = min(len(toks), end_pos + max_len)
        copied: list[int] = []
        excluded = self.excluded_token_ids
        has_excluded = self._has_excluded
        for pos in range(end_pos, max_end):
            tok = toks[pos]
            if tok < 0 or (has_excluded and tok in excluded):
                break
            copied.append(tok)
        return copied

    def _choose_pad_token(self, pad_token_id: int | None) -> int:
        if pad_token_id is not None and self._is_valid_token(int(pad_token_id)):
            return int(pad_token_id)
        return self.last_valid_token(0)

    def match(
        self,
        *,
        cap_k: int,
        pad_to_k: int,
        max_model_len: int | None = None,
        pad_token_id: int | None = None,
    ) -> LookupMatch:
        if pad_to_k < 0:
            raise ValueError(f"pad_to_k must be >= 0, got {pad_to_k}")
        eff_len = len(self.tokens)
        pad_tok = self._choose_pad_token(pad_token_id)
        miss = LookupMatch(
            matched=False,
            match_len=0,
            match_pos=-1,
            valid_len=0,
            tokens=(pad_tok,) * pad_to_k,
        )
        if cap_k <= 0 or pad_to_k == 0 or eff_len <= self.min_n:
            return miss

        remaining_budget = min(int(cap_k), int(pad_to_k))
        if max_model_len is not None:
            remaining_budget = min(remaining_budget, int(max_model_len) - eff_len)
        if remaining_budget <= 0:
            return miss

        found = self._find_match()
        if found is None:
            return miss
        match_len, end_pos = found
        copied = self._extract_continuation(end_pos, remaining_budget)
        if not copied:
            return miss
        valid_len = len(copied)
        if valid_len < pad_to_k:
            copied.extend([pad_tok] * (pad_to_k - valid_len))
        return LookupMatch(
            matched=True,
            match_len=match_len,
            match_pos=end_pos - match_len,
            valid_len=valid_len,
            tokens=tuple(copied),
        )

    def match_extended(
        self,
        *,
        max_window: int,
    ) -> ExtendedMatch | None:
        """Find the best suffix match and return up to ``max_window`` continuation tokens."""
        if max_window <= 0 or len(self.tokens) <= self.min_n:
            return None
        found = self._find_match()
        if found is None:
            return None
        match_len, end_pos = found
        copied = self._extract_continuation(end_pos, max_window)
        if not copied:
            return None
        return ExtendedMatch(
            match_len=match_len,
            match_pos=end_pos - match_len,
            cont_tokens=tuple(copied),
        )


class LookupMatcher:
    """Factory and stateless convenience wrapper around ``IncrementalSuffixIndex``."""

    def __init__(
        self,
        *,
        min_n: int = DEFAULT_LOOKUP_MIN_N,
        max_n: int = DEFAULT_LOOKUP_MAX_N,
        excluded_token_ids: frozenset[int] = frozenset(),
        keep_place: bool = False,
    ) -> None:
        if min_n < 1:
            raise ValueError(f"min_n must be >= 1, got {min_n}")
        if max_n < min_n:
            raise ValueError(f"max_n ({max_n}) must be >= min_n ({min_n})")
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.excluded_token_ids = frozenset(excluded_token_ids)
        self.keep_place = bool(keep_place)

    def create_index(
        self, initial_tokens: Sequence[int] | None = None
    ) -> IncrementalSuffixIndex:
        idx = IncrementalSuffixIndex(
            min_n=self.min_n,
            max_n=self.max_n,
            excluded_token_ids=self.excluded_token_ids,
            keep_place=self.keep_place,
        )
        if initial_tokens:
            idx.extend(initial_tokens)
        return idx

    def match(
        self,
        history: Sequence[int],
        *,
        cap_k: int,
        pad_to_k: int,
        total_len: int | None = None,
        max_model_len: int | None = None,
        pad_token_id: int | None = None,
    ) -> LookupMatch:
        eff_len = (
            len(history) if total_len is None else min(int(total_len), len(history))
        )
        idx = self.create_index(history[:eff_len])
        return idx.match(
            cap_k=cap_k,
            pad_to_k=pad_to_k,
            max_model_len=max_model_len,
            pad_token_id=pad_token_id,
        )
