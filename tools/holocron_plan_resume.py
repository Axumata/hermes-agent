"""Correlate a Holocron ``plan_id`` to the agent session that proposed it, and
auto-resume that session on a verified human Approve/Deny tap (HERM-0002).

Background
----------
The agent proposes a Holocron plan via an MCP tool that returns
``status: awaiting_approval`` with a ``plan_id``, tells the operator to approve,
and stops.  Holocron's notify fires on plan *create*, not on approve, so nothing
re-engages the agent's session after the operator taps **Approve** — today the
operator must send a manual follow-up ("I approved") before the agent applies.

This module closes that gap with two halves that never share state across the
human/agent boundary:

  * **Capture** (agent side) — when an MCP tool result carries
    ``awaiting_approval`` + a plan id, :func:`observe_tool_result` durably
    records ``plan_id -> session_key`` (it survives the session going idle, and
    a gateway restart, via a small on-disk JSON store).

  * **Actuate** (gateway side) — after a verified human tap POSTs the decision
    to Holocron, the ``hpa:`` callback calls :func:`resolve_plan_decision`,
    which looks up the originating session and hands a continuation turn
    ("plan <id> was approved — apply it") to the gateway's registered resume
    hook.  The agent then applies (or abandons) the plan on its own.

State is module-level — mirroring :mod:`tools.slash_confirm` and
:mod:`tools.approval` — so platform adapters trigger a resume without a
backreference to the ``GatewayRunner``.  The resume hook is registered once at
gateway start.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# resume_reason stamped on the session entry while a plan-decision continuation
# is in flight.  Deliberately NOT a member of the gateway's
# ``_AUTO_RESUME_REASONS`` set: this resume is actuated directly by the tap
# handler, not by the startup/reconnect auto-continue scheduler.
RESUME_REASON = "holocron_plan_decision"

# A recorded link older than this is stale (the plan's approval nonce has long
# since expired) and is pruned on the next write.
LINK_TTL_SECONDS = 24 * 3600

# Marker substring that gates the (cheap) fast-path before any JSON parsing.
_AWAITING = "awaiting_approval"
# Keys under which Holocron exposes the plan id, in preference order.
_ID_KEYS = ("plan_id", "id", "planId")

# plan_id -> {"session_key": str, "created_at": float}
_links: Dict[str, Dict[str, Any]] = {}
_lock = threading.RLock()
_loaded = False
_store_path_override: Optional[Path] = None

# Registered by the gateway: (session_key, continuation_text, decision) -> bool.
ResumeHook = Callable[[str, str, str], Awaitable[bool]]
_resume_hook: Optional[ResumeHook] = None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _store_path() -> Path:
    if _store_path_override is not None:
        return _store_path_override
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "state" / "holocron_plan_links.json"


def _ensure_loaded_locked() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    path = _store_path()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (FileNotFoundError, ValueError, OSError):
        return
    raw = data.get("links") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return
    for pid, meta in raw.items():
        if not isinstance(pid, str) or not isinstance(meta, dict):
            continue
        sk = meta.get("session_key")
        if isinstance(sk, str) and sk:
            _links[pid] = {
                "session_key": sk,
                "created_at": float(meta.get("created_at", 0) or 0),
            }


def _save_locked() -> None:
    try:
        from utils import atomic_json_write

        atomic_json_write(_store_path(), {"links": _links})
    except Exception as exc:  # persistence is best-effort, never fatal
        logger.debug("holocron_plan_resume: persist failed: %s", exc)


def _prune_locked() -> None:
    if not _links:
        return
    cutoff = time.time() - LINK_TTL_SECONDS
    for pid in [
        pid
        for pid, m in _links.items()
        if float(m.get("created_at", 0) or 0) < cutoff
    ]:
        _links.pop(pid, None)


# ---------------------------------------------------------------------------
# Capture (agent side)
# ---------------------------------------------------------------------------

def _scan_for_awaiting_plan(obj: Any, depth: int = 0) -> Optional[str]:
    """Return the id of an ``awaiting_approval`` plan nested anywhere in ``obj``.

    Walks dict values only (never lists), so a plan *list* result — which can
    legitimately contain many ``awaiting_approval`` rows — never false-matches;
    only a single freshly-proposed plan envelope does.  JSON-string payloads
    (some envelopes nest the structured result as text) are parsed in passing.
    """
    if depth > 6 or not isinstance(obj, dict):
        return None
    status = obj.get("status")
    if isinstance(status, str) and status.strip().lower() == _AWAITING:
        for key in _ID_KEYS:
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for val in obj.values():
        if isinstance(val, dict):
            found = _scan_for_awaiting_plan(val, depth + 1)
            if found:
                return found
        elif isinstance(val, str) and _AWAITING in val:
            try:
                parsed = json.loads(val)
            except (ValueError, TypeError):
                continue
            found = _scan_for_awaiting_plan(parsed, depth + 1)
            if found:
                return found
    return None


def _extract_awaiting_plan_id(raw_result: Any) -> Optional[str]:
    """Pull the plan id from an MCP tool result that is awaiting approval.

    Robust to Hermes' result envelope (``{"result": ..., "structuredContent":
    ...}``) and Holocron's plan envelope (``{"ok": true, "data": {...}}``).
    Returns ``None`` when the result is not a single plan awaiting approval.
    """
    if isinstance(raw_result, (str, bytes)):
        try:
            obj = json.loads(raw_result)
        except (ValueError, TypeError):
            return None
    else:
        obj = raw_result
    return _scan_for_awaiting_plan(obj)


def observe_tool_result(
    server_name: str,
    tool_name: str,
    result: Any,
    session_key: str,
) -> Optional[str]:
    """Link ``plan_id -> session_key`` when an MCP tool result awaits approval.

    Called from the MCP tool dispatch on every successful call, so it stays
    cheap (a substring guard before any parse) and never raises.  Returns the
    linked plan id, or ``None`` when the result is not a plan awaiting approval.
    """
    try:
        if not session_key:
            return None
        if isinstance(result, (str, bytes)):
            marker = _AWAITING.encode() if isinstance(result, bytes) else _AWAITING
            if marker not in result:
                return None
        plan_id = _extract_awaiting_plan_id(result)
        if not plan_id:
            return None
        record_plan_session(plan_id, session_key)
        logger.info(
            "holocron_plan_resume: linked plan %s -> session %s (tool=%s/%s)",
            plan_id,
            session_key,
            server_name,
            tool_name,
        )
        return plan_id
    except Exception as exc:  # never break a tool call over bookkeeping
        logger.debug("holocron_plan_resume.observe_tool_result failed: %s", exc)
        return None


def record_plan_session(plan_id: str, session_key: str) -> None:
    """Durably record that ``session_key`` proposed ``plan_id``."""
    if not plan_id or not session_key:
        return
    with _lock:
        _ensure_loaded_locked()
        _prune_locked()
        _links[plan_id] = {"session_key": session_key, "created_at": time.time()}
        _save_locked()


def lookup_plan_session(plan_id: str) -> Optional[str]:
    """Return the session_key linked to ``plan_id``, or ``None`` (non-consuming)."""
    if not plan_id:
        return None
    with _lock:
        _ensure_loaded_locked()
        meta = _links.get(plan_id)
        return meta.get("session_key") if meta else None


def pop_plan_session(plan_id: str) -> Optional[str]:
    """Return and remove the session_key linked to ``plan_id`` (idempotent)."""
    if not plan_id:
        return None
    with _lock:
        _ensure_loaded_locked()
        meta = _links.pop(plan_id, None)
        if meta is not None:
            _save_locked()
        return meta.get("session_key") if meta else None


# ---------------------------------------------------------------------------
# Actuate (gateway side)
# ---------------------------------------------------------------------------

def register_resume_hook(hook: ResumeHook) -> None:
    """Register the gateway's session-resume callback (called once at start)."""
    global _resume_hook
    _resume_hook = hook


def unregister_resume_hook() -> None:
    global _resume_hook
    _resume_hook = None


def _continuation_text(plan_id: str, decision: str) -> str:
    if decision == "approve":
        return (
            f"Holocron plan {plan_id} was approved by the operator — apply it "
            f"now with `plan_apply` and continue the work you proposed it for."
        )
    return (
        f"Holocron plan {plan_id} was denied by the operator — do NOT apply it. "
        f"Reconsider the approach or report back to the operator."
    )


async def resolve_plan_decision(
    plan_id: str,
    decision: str,
    *,
    reason: str = "",
) -> bool:
    """Resume the session that proposed ``plan_id`` after a human decision.

    ``decision`` is ``"approve"`` or ``"reject"``.  Returns ``True`` iff a
    continuation turn was handed to the gateway.

    Idempotent: the link is popped, so a second tap (or a replayed callback)
    finds nothing and is a clean no-op.  An unknown ``plan_id`` (no link) logs
    and returns ``False`` — the caller keeps its prior behaviour.
    """
    if not plan_id:
        return False
    session_key = pop_plan_session(plan_id)
    if not session_key:
        logger.info(
            "holocron_plan_resume: no session linked to plan %s — nothing to resume",
            plan_id,
        )
        return False
    hook = _resume_hook
    if hook is None:
        logger.warning(
            "holocron_plan_resume: plan %s decided but no resume hook registered",
            plan_id,
        )
        return False
    decision_norm = "approve" if decision == "approve" else "reject"
    text = _continuation_text(plan_id, decision_norm)
    try:
        return bool(await hook(session_key, text, decision_norm))
    except Exception as exc:
        logger.error(
            "holocron_plan_resume: resume hook for plan %s failed: %s",
            plan_id,
            exc,
            exc_info=True,
        )
        return False


# ---------------------------------------------------------------------------
# Test support
# ---------------------------------------------------------------------------

def _reset_for_tests(store_path: Optional[Path] = None) -> None:
    """Reset all module state.  Tests only.

    With ``store_path`` set, the next access loads from / persists to that path;
    without it, the store is treated as already-loaded-and-empty so no real
    Hermes home is touched.
    """
    global _loaded, _resume_hook, _store_path_override
    with _lock:
        _links.clear()
        _store_path_override = store_path
        _loaded = store_path is None
        _resume_hook = None
