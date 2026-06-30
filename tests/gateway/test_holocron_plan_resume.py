"""Tests for HERM-0002: auto-resume the agent session on Holocron plan approval.

Covers all four seams of the feature:

  * **Extraction** — recognising a single plan awaiting approval inside the
    various MCP/Holocron result envelopes (and NOT a plan *list*).
  * **Durable link** — record / lookup / pop ``plan_id -> session_key``,
    persisted across a fresh module load.
  * **Resolve** — an Approve callback resumes the right session with the
    apply-continuation; a Deny resumes with the deny-continuation; an unknown
    plan_id is a graceful no-op; double-tap is idempotent.
  * **Gateway delivery** — the resume hook delivers an internal continuation
    turn on the originating session's lane (pinning it against auto-reset).
  * **Telegram wiring** — the ``hpa:`` Approve/Deny tap calls resolve after the
    decision lands in Holocron.
"""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)

from tools import holocron_plan_resume as hpr


@pytest.fixture(autouse=True)
def _isolate_store(tmp_path):
    """Point the link store at a tmp file and reset module state per test."""
    hpr._reset_for_tests(tmp_path / "links.json")
    yield
    hpr._reset_for_tests(None)


# ── Extraction ──────────────────────────────────────────────────────────────

class TestExtraction:
    def test_hermes_envelope_with_structured_content(self):
        result = (
            '{"result": "Plan proposed; awaiting your approval",'
            '"structuredContent": {"ok": true, "data": '
            '{"id": "plan-uuid-1", "status": "awaiting_approval", "kind": "ssh_exec"}}}'
        )
        assert hpr._extract_awaiting_plan_id(result) == "plan-uuid-1"

    def test_structured_only_envelope(self):
        result = {"result": {"ok": True, "data": {"id": "p2", "status": "awaiting_approval"}}}
        import json

        assert hpr._extract_awaiting_plan_id(json.dumps(result)) == "p2"

    def test_top_level_status_and_plan_id(self):
        assert hpr._extract_awaiting_plan_id(
            '{"status": "awaiting_approval", "plan_id": "p3"}'
        ) == "p3"

    def test_nested_json_string_payload(self):
        result = (
            '{"result": "{\\"ok\\": true, \\"data\\": '
            '{\\"id\\": \\"p4\\", \\"status\\": \\"awaiting_approval\\"}}"}'
        )
        assert hpr._extract_awaiting_plan_id(result) == "p4"

    def test_plan_list_does_not_false_match(self):
        # A list of plans (plan_list) can carry awaiting_approval rows but must
        # NOT be treated as a freshly-proposed single plan.
        result = (
            '{"result": {"ok": true, "data": ['
            '{"id": "a", "status": "awaiting_approval"},'
            '{"id": "b", "status": "applied"}]}}'
        )
        assert hpr._extract_awaiting_plan_id(result) is None

    def test_applied_plan_is_not_awaiting(self):
        assert hpr._extract_awaiting_plan_id(
            '{"result": {"ok": true, "data": {"id": "x", "status": "applied"}}}'
        ) is None

    def test_malformed_result_is_none(self):
        assert hpr._extract_awaiting_plan_id("not json {{{") is None
        assert hpr._extract_awaiting_plan_id('{"error": "boom"}') is None


# ── observe_tool_result + durable link ──────────────────────────────────────

class TestObserveAndLink:
    _RESULT = (
        '{"result": "awaiting approval",'
        '"structuredContent": {"ok": true, "data": '
        '{"id": "plan-9", "status": "awaiting_approval"}}}'
    )

    def test_observe_records_link(self):
        pid = hpr.observe_tool_result("holocron", "plan_create", self._RESULT, "sess-A")
        assert pid == "plan-9"
        assert hpr.lookup_plan_session("plan-9") == "sess-A"

    def test_observe_without_session_key_records_nothing(self):
        assert hpr.observe_tool_result("holocron", "plan_create", self._RESULT, "") is None
        assert hpr.lookup_plan_session("plan-9") is None

    def test_observe_ignores_non_awaiting_result(self):
        out = hpr.observe_tool_result(
            "holocron", "plan_list",
            '{"result": {"ok": true, "data": [{"id": "z", "status": "applied"}]}}',
            "sess-A",
        )
        assert out is None

    def test_pop_is_idempotent(self):
        hpr.record_plan_session("plan-9", "sess-A")
        assert hpr.pop_plan_session("plan-9") == "sess-A"
        assert hpr.pop_plan_session("plan-9") is None  # already consumed

    def test_link_survives_fresh_module_load(self, tmp_path):
        store = tmp_path / "persist.json"
        hpr._reset_for_tests(store)
        hpr.record_plan_session("plan-9", "sess-A")
        # Simulate a gateway restart: drop in-memory state, reload from disk.
        hpr._reset_for_tests(store)
        assert hpr.lookup_plan_session("plan-9") == "sess-A"

    def test_stale_links_pruned_on_write(self):
        with hpr._lock:
            hpr._ensure_loaded_locked()
            hpr._links["old"] = {"session_key": "s", "created_at": 0.0}
        hpr.record_plan_session("fresh", "sess-A")  # triggers prune
        assert hpr.lookup_plan_session("old") is None
        assert hpr.lookup_plan_session("fresh") == "sess-A"


# ── resolve_plan_decision ───────────────────────────────────────────────────

class TestResolve:
    @pytest.mark.asyncio
    async def test_approve_resumes_right_session_with_apply_continuation(self):
        calls = []

        async def _hook(session_key, text, decision):
            calls.append((session_key, text, decision))
            return True

        hpr.register_resume_hook(_hook)
        hpr.record_plan_session("plan-9", "sess-A")

        ok = await hpr.resolve_plan_decision("plan-9", "approve")
        assert ok is True
        assert len(calls) == 1
        sk, text, decision = calls[0]
        assert sk == "sess-A"
        assert decision == "approve"
        assert "plan-9" in text
        assert "plan_apply" in text
        # Link consumed.
        assert hpr.lookup_plan_session("plan-9") is None

    @pytest.mark.asyncio
    async def test_deny_resumes_with_deny_continuation(self):
        calls = []

        async def _hook(session_key, text, decision):
            calls.append((session_key, text, decision))
            return True

        hpr.register_resume_hook(_hook)
        hpr.record_plan_session("plan-9", "sess-A")

        ok = await hpr.resolve_plan_decision("plan-9", "reject")
        assert ok is True
        sk, text, decision = calls[0]
        assert sk == "sess-A"
        assert decision == "reject"
        assert "do NOT apply" in text.lower() or "do not apply" in text.lower()

    @pytest.mark.asyncio
    async def test_unknown_plan_is_graceful_noop(self):
        hook = AsyncMock(return_value=True)
        hpr.register_resume_hook(hook)
        ok = await hpr.resolve_plan_decision("never-seen", "approve")
        assert ok is False
        hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_double_resolve_is_idempotent(self):
        hook = AsyncMock(return_value=True)
        hpr.register_resume_hook(hook)
        hpr.record_plan_session("plan-9", "sess-A")

        assert await hpr.resolve_plan_decision("plan-9", "approve") is True
        assert await hpr.resolve_plan_decision("plan-9", "approve") is False
        hook.assert_awaited_once()  # second tap did not re-resume

    @pytest.mark.asyncio
    async def test_no_hook_registered_returns_false(self):
        hpr.record_plan_session("plan-9", "sess-A")
        assert await hpr.resolve_plan_decision("plan-9", "approve") is False


# ── Gateway delivery hook (GatewayRunner._resume_holocron_session) ───────────

from gateway.platforms.base import MessageEvent, MessageType  # noqa: E402
from gateway.run import GatewayRunner  # noqa: E402


def _fake_runner(entry, adapters):
    store = SimpleNamespace(
        _lock=threading.RLock(),
        _ensure_loaded_locked=lambda: None,
        _entries={"sess-A": entry} if entry is not None else {},
        mark_resume_pending=MagicMock(return_value=True),
    )
    return SimpleNamespace(
        session_store=store,
        adapters=adapters,
        _holocron_resume_reason="holocron_plan_decision",
    )


class TestGatewayResumeHook:
    @pytest.mark.asyncio
    async def test_delivers_internal_continuation_to_right_session(self):
        adapter = SimpleNamespace(handle_message=AsyncMock())
        origin = SimpleNamespace(platform="telegram")
        entry = SimpleNamespace(origin=origin, suspended=False)
        runner = _fake_runner(entry, {"telegram": adapter})

        ok = await GatewayRunner._resume_holocron_session(
            runner, "sess-A", "apply plan-9 now", "approve"
        )
        assert ok is True
        # Lane pinned against idle/daily auto-reset.
        runner.session_store.mark_resume_pending.assert_called_once()
        assert runner.session_store.mark_resume_pending.call_args.args[0] == "sess-A"
        assert (
            runner.session_store.mark_resume_pending.call_args.kwargs["reason"]
            == "holocron_plan_decision"
        )
        # Internal continuation turn on the originating lane.
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.call_args.args[0]
        assert isinstance(event, MessageEvent)
        assert event.text == "apply plan-9 now"
        assert event.internal is True
        assert event.source is origin
        assert event.message_type == MessageType.TEXT

    @pytest.mark.asyncio
    async def test_unknown_session_is_noop(self):
        adapter = SimpleNamespace(handle_message=AsyncMock())
        runner = _fake_runner(None, {"telegram": adapter})
        ok = await GatewayRunner._resume_holocron_session(
            runner, "sess-A", "txt", "approve"
        )
        assert ok is False
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_suspended_session_not_resumed(self):
        adapter = SimpleNamespace(handle_message=AsyncMock())
        origin = SimpleNamespace(platform="telegram")
        entry = SimpleNamespace(origin=origin, suspended=True)
        runner = _fake_runner(entry, {"telegram": adapter})
        ok = await GatewayRunner._resume_holocron_session(
            runner, "sess-A", "txt", "approve"
        )
        assert ok is False
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_offline_adapter_does_not_pin_or_dispatch(self):
        origin = SimpleNamespace(platform="telegram")
        entry = SimpleNamespace(origin=origin, suspended=False)
        runner = _fake_runner(entry, {})  # adapter offline
        ok = await GatewayRunner._resume_holocron_session(
            runner, "sess-A", "txt", "approve"
        )
        assert ok is False
        runner.session_store.mark_resume_pending.assert_not_called()


# ── Telegram hpa: wiring ────────────────────────────────────────────────────

def _ensure_telegram_mock():
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return
    mod = MagicMock()
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})
    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from plugins.platforms.telegram.adapter import TelegramAdapter  # noqa: E402
from gateway.config import PlatformConfig  # noqa: E402

NONCE = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6abcd"


def _make_adapter():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    adapter._holocron_base_url = "https://holo.test"
    return adapter


async def _send(adapter):
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
    return await adapter.send_plan_approval(
        chat_id="12345", plan_id="plan-123", nonce=NONCE, action="do x",
        kind="ssh_exec", risk="high", tier="prod", project="svc",
        commands=["echo hi"], params={}, nonce_expires_at="",
    )


def _callback(adapter, data):
    query = AsyncMock()
    query.data = data
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_thread_id = None
    query.from_user = MagicMock()
    query.from_user.id = "12345"
    query.from_user.first_name = "Owner"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query
    return update, query


class TestTelegramHpaWiring:
    @pytest.mark.asyncio
    async def test_approve_tap_triggers_resume(self):
        adapter = _make_adapter()
        await _send(adapter)
        aid = next(iter(adapter._plan_approvals.keys()))
        adapter._post_plan_decision = AsyncMock(return_value=True)

        with patch.object(hpr, "resolve_plan_decision", AsyncMock(return_value=True)) as res:
            update, _ = _callback(adapter, f"hpa:approve:{aid}")
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
                await adapter._handle_callback_query(update, MagicMock())

        res.assert_awaited_once()
        assert res.await_args.args[0] == "plan-123"
        assert res.await_args.args[1] == "approve"

    @pytest.mark.asyncio
    async def test_deny_tap_triggers_resume(self):
        adapter = _make_adapter()
        await _send(adapter)
        aid = next(iter(adapter._plan_approvals.keys()))
        adapter._post_plan_decision = AsyncMock(return_value=True)

        with patch.object(hpr, "resolve_plan_decision", AsyncMock(return_value=True)) as res:
            update, _ = _callback(adapter, f"hpa:reject:{aid}")
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
                await adapter._handle_callback_query(update, MagicMock())

        res.assert_awaited_once()
        assert res.await_args.args[1] == "reject"

    @pytest.mark.asyncio
    async def test_failed_decision_does_not_resume(self):
        adapter = _make_adapter()
        await _send(adapter)
        aid = next(iter(adapter._plan_approvals.keys()))
        adapter._post_plan_decision = AsyncMock(return_value=False)  # Holocron unreachable

        with patch.object(hpr, "resolve_plan_decision", AsyncMock(return_value=True)) as res:
            update, _ = _callback(adapter, f"hpa:approve:{aid}")
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
                await adapter._handle_callback_query(update, MagicMock())

        res.assert_not_awaited()
