"""Oracle-leakage audit for states and prompts.

Checks (any failure raises LeakageError and the round does not call the planner):
  1. no material-ID token (wbm-<n>-<n>, mp-<n>) in the state or prompt text
  2. no forbidden field name (oracle / DFT / relaxed-structure columns)
  3. the revealed history equals Oracle.revealed_ids exactly
  4. canary rebuild: the state is rebuilt from an oracle whose lookup has a
     planted extreme label on an unrevealed candidate; the bytes must be
     identical (proves determinism and that unrevealed labels cannot enter)
"""
from __future__ import annotations

from .sanitize import CANARY_VALUE, ID_PATTERNS, sanitize_free_text, text_violations  # noqa: F401
from .state import LeakageError, state_bytes, state_sha256


def audit_text(text: str, where: str) -> None:
    v = text_violations(text)
    if v:
        raise LeakageError(f"{where}: " + "; ".join(v))


def audit_state(state: dict, *, history_ids: set, oracle_revealed_ids: set, canary_rebuild) -> dict:
    """canary_rebuild: zero-argument callable returning the state rebuilt with a planted canary."""
    raw = state_bytes(state)
    violations = text_violations(raw.decode())
    if history_ids != oracle_revealed_ids:
        violations.append(f"revealed history ({len(history_ids)}) != oracle revealed set "
                          f"({len(oracle_revealed_ids)})")
    rebuilt = canary_rebuild()
    identical = state_bytes(rebuilt) == raw
    if not identical:
        violations.append("canary rebuild differs from the state (nondeterministic or leaking builder)")
    report = {"state_sha256": state_sha256(state), "state_chars": len(raw),
              "n_revealed": len(history_ids), "canary_rebuild_identical": identical,
              "violations": violations, "passed": not violations}
    if violations:
        raise LeakageError("state audit failed: " + "; ".join(violations))
    return report
