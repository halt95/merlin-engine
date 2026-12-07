# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pure helpers for fixed-width Hy4 copy proposals and acceptance observations."""


def suffix_tokens(tokens, width=3, match=16, scan=4096):
    """Rightmost match with a complete, already committed continuation."""
    if min(width, match, scan) < 1:
        raise ValueError("positive width, match and scan required")
    n = len(tokens)
    if n < match + width:
        return None
    suffix = list(tokens[n - match:n])
    for start in range(n - match - width, max(0, n - scan) - 1, -1):
        if list(tokens[start:start + match]) == suffix:
            return list(tokens[start + match:start + match + width])
    return None


def verification_record(k, emitted, rejected):
    """Raw verifier counts, before EOS/output-budget truncation by the client."""
    if emitted == 0 or k == 0:
        return None
    if not (0 <= k and 1 <= emitted <= k + 1
            and emitted + rejected == k + 1):
        raise ValueError("inconsistent verification counts")
    accepted = emitted - 1
    return dict(k=k, raw_emitted=emitted, accepted=accepted,
                survival=[int(accepted >= i) for i in range(1, k + 1)],
                first_rejection=emitted if accepted < k else None,
                bonus=int(accepted == k))


def validate_lookup(k, draft_method, rejection_method, adaptive):
    # Target temperature is unrestricted: a greedy proposal is a point mass.
    if (k != 3 or draft_method != "greedy"
            or rejection_method != "standard" or adaptive):
        raise ValueError("Hy4 lookup requires fixed K3, greedy proposals, "
                         "standard rejection and adaptive verification off")
