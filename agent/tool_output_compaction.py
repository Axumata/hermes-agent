"""HERM-0003 — tool-output-tier auto-compaction (the cheap, continuous tier).

A SECOND compaction tier, smaller and more frequent than the 500K whole-context
preflight cliff in ``agent/turn_context.py``. It fires on a **tool-output token
budget**: once the ``role:tool`` messages accumulated in the live context reach
``compression.tool_output_budget_tokens`` (default 50K), the *older* tool
results are summarized away via the existing :func:`compress_context` machinery,
running on the cheap ``auxiliary.tool_compression`` model (Haiku by default — the
~50K budget fits its 200K window with room to spare).

This is a structural context-hygiene constraint, not a heuristic the agent opts
into: the system summarizes tool noise continuously so the live window stays
lean regardless of whether the agent chooses to delegate.

Design notes (why this is one isolated module + a tiny ``turn_context`` hook):

* **Reuse, don't reinvent.** The whole offload is one call to
  :func:`agent.conversation_compression.compress_context`. We only *temporarily*
  retune the existing ``agent.context_compressor`` for a tool-focused, recent-
  turn-protecting, cheap-model pass, then restore every field in a ``finally``.
* **"Since the last offload" is stateless by construction.** An offload removes
  the summarized ``role:tool`` messages from the live context (they are archived
  ``active=0`` + recoverable, not deleted). So summing the ``role:tool`` tokens
  *currently live* in ``messages`` already measures exactly what accumulated
  since the last offload — no fragile index marker that compaction would
  invalidate.
* **Fail-open is the prime directive (hot path).** ANY error/timeout in the
  budget check or the offload is swallowed and the caller proceeds with the
  original, unmutated ``messages``. A summarizer failure must never drop,
  truncate, or corrupt the turn.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from agent.model_metadata import estimate_messages_tokens_rough

logger = logging.getLogger(__name__)

# Rough chars-per-token, matching estimate_messages_tokens_rough's divisor. Used
# only for the cheap pre-gate that decides whether the (still cheap) rough
# estimate is worth running at all.
_CHARS_PER_TOKEN = 4

# Focus instruction handed to the summarizer so the tool tier preserves SALIENT
# FINDINGS with concrete references — file:line, command→result essence, error
# text, config values — instead of a vacuous "ran N tools". Also surfaces the
# recoverability contract (raw turns are archived + session-searchable).
_TOOL_OUTPUT_FOCUS = (
    "tool outputs and findings from file reads, code searches, and command "
    "executions. PRESERVE concrete specifics: exact file paths WITH line numbers "
    "(file:line), the essence of each command and its result, error messages "
    "verbatim, config/values discovered, and anything the assistant still needs "
    "to act on. NEVER write vacuous summaries like 'ran several tools' or "
    "'read some files' — capture the actual findings. End the summary with a "
    "one-line note: 'Raw tool output from these turns is archived and "
    "recoverable via session-search if a specific detail is missing here.'"
)


def _tool_output_budget(agent: Any) -> int:
    """Resolve ``compression.tool_output_budget_tokens`` (0/absent ⇒ off).

    Cached on the agent — config is per-session and re-reading config.yaml every
    turn would be wasteful. Any resolution error disables the tier (returns 0).
    """
    cached = getattr(agent, "_tool_output_budget_tokens_cached", None)
    if cached is not None:
        return cached
    budget = 0
    protect_turns = 4
    try:
        from hermes_cli.config import load_config

        comp = (load_config() or {}).get("compression", {})
        if isinstance(comp, dict):
            budget = int(comp.get("tool_output_budget_tokens", 0) or 0)
            protect_turns = int(comp.get("tool_output_protect_recent_turns", 4) or 4)
    except Exception:
        logger.debug("tool-output budget config read failed", exc_info=True)
        budget = 0
    budget = max(0, budget)
    protect_turns = max(1, protect_turns)
    agent._tool_output_budget_tokens_cached = budget
    agent._tool_output_protect_recent_turns_cached = protect_turns
    return budget


def _tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The ``role:tool`` result messages — the heavy, summarizable tool output."""
    return [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]


def _tail_start_for_recent_turns(messages: List[Dict[str, Any]], k_turns: int) -> int:
    """Index where the most-recent ``k_turns`` user turns begin.

    Walks backward counting ``role:user`` messages; the index of the k-th-from-
    last user message marks the start of the protected tail. Everything from
    there to the end is kept raw (never summarized) so in-flight read→act data
    survives. Returns 0 when there are fewer than ``k_turns`` user messages.
    """
    if k_turns <= 0:
        return len(messages)
    seen = 0
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "user":
            seen += 1
            if seen >= k_turns:
                return i
    return 0


def should_compact_tool_output(
    agent: Any,
    messages: List[Dict[str, Any]],
    budget: int,
) -> bool:
    """Cheap gate: have live ``role:tool`` tokens reached the budget?

    Mirrors ``turn_context._should_run_preflight_estimate``: a char-cheap pre-gate
    first, then the (still cheap, char-based) rough token estimate as the
    authoritative-enough signal. Never raises — a False on error fails open.
    """
    if budget <= 0:
        return False
    try:
        tool_msgs = _tool_messages(messages)
        if not tool_msgs:
            return False
        # Cheap pre-gate: if the raw char volume can't possibly reach the budget
        # (chars/4 < budget), skip the slightly-more-careful estimate entirely.
        approx_chars = sum(len(str(m.get("content", ""))) for m in tool_msgs)
        if approx_chars // _CHARS_PER_TOKEN < budget:
            return False
        return estimate_messages_tokens_rough(tool_msgs) >= budget
    except Exception:
        logger.debug("tool-output budget check failed — skipping", exc_info=True)
        return False


def maybe_compact_tool_output(
    agent: Any,
    messages: List[Dict[str, Any]],
    system_message: Optional[str],
    *,
    task_id: str = "default",
    preflight_compacted: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[str], bool]:
    """Run the tool-output tier if its budget is met. Fully fail-open.

    Returns ``(messages, new_system_prompt_or_None, did_offload)``. On any error,
    or when the tier does not fire, returns the ORIGINAL ``messages`` unchanged,
    ``None`` system prompt, and ``False`` — the caller proceeds with raw context.

    Two-tier coordination: when the 500K preflight tier already compacted this
    turn (``preflight_compacted``), this tier is skipped so the same turn is
    never double-processed.
    """
    try:
        if preflight_compacted:
            return messages, None, False
        if not getattr(agent, "compression_enabled", False):
            return messages, None, False

        budget = _tool_output_budget(agent)
        if budget <= 0:
            return messages, None, False
        if not should_compact_tool_output(agent, messages, budget):
            return messages, None, False

        compressor = getattr(agent, "context_compressor", None)
        if compressor is None:
            return messages, None, False

        protect_turns = int(getattr(agent, "_tool_output_protect_recent_turns_cached", 4))
        tail_start = _tail_start_for_recent_turns(messages, protect_turns)
        tail_msgs = messages[tail_start:]
        tail_tokens = estimate_messages_tokens_rough(tail_msgs) if tail_msgs else 0
        tail_count = len(tail_msgs)

        approx_tokens = estimate_messages_tokens_rough(messages)
        logger.info(
            "tool-output tier: offloading — live role:tool tokens >= %s budget "
            "(protecting last %d turns / %d msgs, ~%s tail tokens)",
            f"{budget:,}", protect_turns, tail_count, f"{tail_tokens:,}",
        )

        # ── Temporarily retune the shared compressor for a tool-focused pass ──
        # cheap role, recent-turn protection sized to the last K turns, and
        # in-place archival (active=0, FTS-recoverable). Everything is restored
        # in finally so the 500K tier and any other caller are unaffected.
        from agent.conversation_compression import compress_context

        saved = {
            "summary_task": getattr(compressor, "summary_task", None),
            "protect_last_n": compressor.protect_last_n,
            "tail_token_budget": compressor.tail_token_budget,
            "abort_on_summary_failure": compressor.abort_on_summary_failure,
            "in_place": getattr(agent, "compression_in_place", False),
        }
        had_summary_task = hasattr(compressor, "summary_task")
        try:
            compressor.summary_task = "tool_compression"
            # Fail-open posture for this frequent best-effort tier: if the
            # summarizer errors, ABORT (leave raw context untouched, retry next
            # turn) instead of inserting a degraded "summary unavailable"
            # placeholder that would drop the middle. A failure must never
            # truncate or corrupt the turn.
            compressor.abort_on_summary_failure = True
            # Protect at least the last K turns: a message-count floor plus a
            # token budget sized to the tail so the backward tail-walk never
            # cuts into the recent turns. The walk only ever extends the tail
            # (protecting MORE), so the last K turns are guaranteed raw.
            compressor.protect_last_n = max(compressor.protect_last_n, tail_count, 3)
            compressor.tail_token_budget = max(tail_tokens, 1)
            # Force in-place so raw turns are soft-archived (active=0, compacted=1,
            # session-searchable + recoverable) under the same id instead of a
            # session rotation.
            agent.compression_in_place = True

            compressed, new_sp = compress_context(
                agent,
                messages,
                system_message or "",
                approx_tokens=approx_tokens,
                task_id=task_id,
                focus_topic=_TOOL_OUTPUT_FOCUS,
            )
        finally:
            # Restore every field we touched, no matter what happened.
            if had_summary_task:
                compressor.summary_task = saved["summary_task"]
            else:
                try:
                    del compressor.summary_task
                except AttributeError:
                    pass
            compressor.protect_last_n = saved["protect_last_n"]
            compressor.tail_token_budget = saved["tail_token_budget"]
            compressor.abort_on_summary_failure = saved["abort_on_summary_failure"]
            agent.compression_in_place = saved["in_place"]

        # compress_context returns the input unchanged on a no-op / aborted
        # summary (aux LLM failed). Only adopt the result when it actually made
        # progress; otherwise the turn proceeds with raw messages intact.
        if compressed is not None and len(compressed) < len(messages):
            logger.info(
                "tool-output tier: offloaded %d -> %d messages",
                len(messages), len(compressed),
            )
            return compressed, new_sp, True
        return messages, None, False
    except Exception:
        # Prime directive: a tool-tier failure NEVER corrupts the turn.
        logger.warning(
            "tool-output tier compaction failed — proceeding with raw context",
            exc_info=True,
        )
        return messages, None, False


__all__ = [
    "maybe_compact_tool_output",
    "should_compact_tool_output",
]
