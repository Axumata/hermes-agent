"""Tests for the HERM-0003 tool-output-tier auto-compaction.

A second, smaller compaction tier (``agent/tool_output_compaction.py``) fires on a
tool-output token budget — independent of the 500K whole-context preflight cliff —
so accumulated ``role:tool`` noise is summarized continuously via the cheap
``tool_compression`` auxiliary model while the live context stays lean.

Coverage:
  * budget gate fires at/above budget but NOT below (and ignores non-tool tokens)
  * the most-recent K turns are protected (stay raw / active=1)
  * archives-not-deletes: pre-compaction turns stay active=0 + FTS-recoverable
  * fail-open: a raised summarizer error leaves the turn (and the DB) intact
  * two-tier guard: skipped when the 500K preflight already compacted the turn
  * the cheap ``tool_compression`` role is the one actually used
  * the config defaults and the compressor's summary-role override wiring
"""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.tool_output_compaction import (
    maybe_compact_tool_output,
    should_compact_tool_output,
)


# ── builders ────────────────────────────────────────────────────────────────

def _asst_tc(cid, name="read_file"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": name, "arguments": '{"path":"x"}'},
        }],
    }


def _tool(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def _big_tool_transcript():
    """A transcript dominated by older tool output, ending in 2 text-only turns."""
    messages = []
    for i in range(6):
        messages.append({"role": "user", "content": f"old request {i}"})
        messages.append(_asst_tc(f"call{i}"))
        marker = "ZEBRAFINDING" if i == 0 else f"oldfind{i}"
        messages.append(_tool(f"call{i}", f"{marker} result file{i}.py:{i} " + "z" * 400))
    messages.append({"role": "user", "content": "recent turn ONE"})
    messages.append({"role": "assistant", "content": "reply one"})
    messages.append({"role": "user", "content": "recent turn TWO is the LATEST"})
    messages.append({"role": "assistant", "content": "reply two"})
    return messages


# ── budget gate ─────────────────────────────────────────────────────────────

class TestBudgetGate:
    def test_fires_at_or_above_budget_not_below(self):
        budget = 100  # tokens ≈ 400 chars
        below = [_tool("c1", "x" * 100)]                       # ~25 tokens
        assert should_compact_tool_output(None, below, budget) is False

        at_or_above = [_tool("c1", "x" * 500), _tool("c2", "y" * 200)]  # ~175 tokens
        assert should_compact_tool_output(None, at_or_above, budget) is True

    def test_ignores_non_tool_tokens(self):
        budget = 100
        # A huge USER message must not count toward the tool-output budget.
        only_user = [{"role": "user", "content": "x" * 8000}]
        assert should_compact_tool_output(None, only_user, budget) is False

    def test_zero_budget_is_off(self):
        big = [_tool("c1", "x" * 4000)]
        assert should_compact_tool_output(None, big, 0) is False


# ── two-tier coordination + config-off short circuits ───────────────────────

class TestShortCircuits:
    def test_two_tier_guard_skips_when_preflight_compacted(self):
        agent = SimpleNamespace(compression_enabled=True)
        msgs = [_tool("c1", "x" * 4000)]
        out, sp, did = maybe_compact_tool_output(
            agent, msgs, "sys", preflight_compacted=True
        )
        assert did is False
        assert out is msgs
        assert sp is None

    def test_disabled_when_budget_zero(self):
        agent = SimpleNamespace(
            compression_enabled=True,
            _tool_output_budget_tokens_cached=0,
        )
        msgs = [_tool("c1", "x" * 4000)]
        out, sp, did = maybe_compact_tool_output(agent, msgs, "sys")
        assert did is False
        assert out is msgs

    def test_disabled_when_compression_off(self):
        agent = SimpleNamespace(
            compression_enabled=False,
            _tool_output_budget_tokens_cached=100,
        )
        msgs = [_tool("c1", "x" * 4000)]
        out, sp, did = maybe_compact_tool_output(agent, msgs, "sys")
        assert did is False
        assert out is msgs


# ── fail-open on an unexpected error (no DB) ────────────────────────────────

class TestFailOpenUnit:
    def test_unexpected_error_returns_original_and_restores_compressor(self):
        compressor = SimpleNamespace(
            protect_last_n=20, tail_token_budget=5000, abort_on_summary_failure=False
        )
        agent = SimpleNamespace(
            compression_enabled=True,
            compression_in_place=False,
            context_compressor=compressor,
            _tool_output_budget_tokens_cached=100,
            _tool_output_protect_recent_turns_cached=2,
        )
        msgs = [_tool(f"c{i}", "x" * 500) for i in range(5)]  # over the 100 budget

        import agent.conversation_compression as cc

        def _boom(*a, **k):
            raise RuntimeError("boom")

        with patch.object(cc, "compress_context", _boom):
            out, sp, did = maybe_compact_tool_output(agent, msgs, "sys")

        assert did is False
        assert out is msgs
        assert sp is None
        # Every temporarily-overridden field is restored.
        assert compressor.protect_last_n == 20
        assert compressor.tail_token_budget == 5000
        assert compressor.abort_on_summary_failure is False
        assert not hasattr(compressor, "summary_task")
        assert agent.compression_in_place is False


# ── compressor summary-role override (the one-line context_compressor hook) ──

class TestSummaryTaskOverride:
    def _resp(self):
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "## Completed Actions\n1. did things"
        return resp

    def test_default_role_is_compression_override_is_tool_compression(self):
        from agent.context_compressor import ContextCompressor

        with patch("agent.context_compressor.get_model_context_length", return_value=200000):
            c = ContextCompressor(model="test/model", quiet_mode=True)
        turns = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "there"},
        ]

        with patch("agent.context_compressor.call_llm", return_value=self._resp()) as m:
            c._generate_summary(turns)
        assert m.call_args.kwargs["task"] == "compression"

        c.summary_task = "tool_compression"
        with patch("agent.context_compressor.call_llm", return_value=self._resp()) as m:
            c._generate_summary(turns)
        assert m.call_args.kwargs["task"] == "tool_compression"


# ── config defaults ─────────────────────────────────────────────────────────

class TestConfigDefaults:
    def test_compression_tool_tier_keys(self):
        from hermes_cli.config import DEFAULT_CONFIG

        comp = DEFAULT_CONFIG["compression"]
        assert comp["tool_output_budget_tokens"] == 50000
        assert comp["tool_output_protect_recent_turns"] == 4

    def test_tool_compression_aux_role_defaults_to_cheap_haiku(self):
        from hermes_cli.config import DEFAULT_CONFIG

        aux = DEFAULT_CONFIG["auxiliary"]["tool_compression"]
        assert aux["provider"] == "openrouter"
        assert aux["model"] == "anthropic/claude-haiku-4.5"


# ── integration: real SessionDB + AIAgent + real compressor ─────────────────

def _make_agent(db, sid):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            session_db=db,
            session_id=sid,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.compression_enabled = True
    # Skip the network feasibility probe on first compaction.
    agent._compression_feasibility_checked = True
    # Small protected head so the older tool turns fall in the compressible middle.
    agent.context_compressor.protect_first_n = 1
    # Drive the tier deterministically (bypass config read).
    agent._tool_output_budget_tokens_cached = 200
    agent._tool_output_protect_recent_turns_cached = 2
    return agent


def _seed(db, sid, messages):
    db.create_session(sid, "cli", model="test/model")
    for m in messages:
        db.append_message(
            session_id=sid,
            role=m["role"],
            content=m.get("content") or "(tool_call)",
        )


def _summary_response():
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = (
        "## Completed Actions\n1. read file0.py:0 — found config\n"
        "## Relevant Files\n- file0.py:0\n"
        "## Critical Context\nRaw tool output from these turns is archived and "
        "recoverable via session-search if a specific detail is missing here."
    )
    return resp


class TestToolTierIntegration:
    def test_offload_protects_recent_turns_archives_raw_and_uses_cheap_model(self):
        from hermes_state import SessionDB
        from agent.context_compressor import (
            COMPRESSED_SUMMARY_METADATA_KEY,
            SUMMARY_PREFIX,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = SessionDB(db_path=Path(tmp) / "t.db")
            sid = "20260630_120000_aaaaaa"
            messages = _big_tool_transcript()
            _seed(db, sid, messages)
            agent = _make_agent(db, sid)

            with patch(
                "agent.context_compressor.call_llm", return_value=_summary_response()
            ) as m:
                compressed, new_sp, did = maybe_compact_tool_output(
                    agent, messages, "sys", task_id="t"
                )

            # The tier fired and actually shrank the live context.
            assert did is True
            assert len(compressed) < len(messages)

            # The cheap tool_compression role was the one used.
            assert m.call_args.kwargs["task"] == "tool_compression"

            # Most-recent turn survives RAW in the live context.
            blob = "\n".join(str(x.get("content", "")) for x in compressed)
            assert "recent turn TWO is the LATEST" in blob

            # A compaction summary was inserted.
            assert any(
                x.get(COMPRESSED_SUMMARY_METADATA_KEY)
                or SUMMARY_PREFIX in str(x.get("content", ""))
                for x in compressed
            )

            # ARCHIVES, doesn't delete: the pre-compaction turns are soft-archived
            # (active=0) under the SAME id — searchable + recoverable.
            all_rows = db.get_messages(sid, include_inactive=True)
            archived = [r for r in all_rows if not r.get("active", 1)]
            assert archived, "pre-compaction turns must be archived, not deleted"
            assert any("ZEBRAFINDING" in str(r.get("content", "")) for r in archived)

            # And the archived raw output is FTS-recoverable at active=0.
            hit = db._conn.execute(
                "SELECT 1 FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                "WHERE m.session_id = ? AND messages_fts MATCH 'ZEBRAFINDING' "
                "AND m.active = 0 LIMIT 1",
                (sid,),
            ).fetchone()
            assert hit is not None

            # In-place: the session id never rotated.
            assert agent.session_id == sid

    def test_fail_open_summarizer_error_leaves_turn_and_db_intact(self):
        from hermes_state import SessionDB

        with tempfile.TemporaryDirectory() as tmp:
            db = SessionDB(db_path=Path(tmp) / "t.db")
            sid = "20260630_130000_bbbbbb"
            messages = _big_tool_transcript()
            _seed(db, sid, messages)
            agent = _make_agent(db, sid)

            live_before = db.get_messages_as_conversation(sid)

            with patch(
                "agent.context_compressor.call_llm",
                side_effect=RuntimeError("aux provider down"),
            ):
                out, sp, did = maybe_compact_tool_output(
                    agent, messages, "sys", task_id="t"
                )

            # The turn is fully intact: no offload, original messages returned.
            assert did is False
            assert out is messages
            assert sp is None

            # The DB was NOT mutated — nothing archived, live context unchanged.
            all_rows = db.get_messages(sid, include_inactive=True)
            assert all(r.get("active", 1) for r in all_rows)
            assert len(db.get_messages_as_conversation(sid)) == len(live_before)

            # The forced fail-open abort flag was restored afterwards.
            assert agent.context_compressor.abort_on_summary_failure is False
