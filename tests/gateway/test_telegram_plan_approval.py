"""Tests for Holocron out-of-band plan approval over Telegram (HOLO-0001).

The security contract under test: the agent proposes a plan; only a verified
human tap actuates it; the one-time approval nonce lives ONLY in server-side
gateway state and never appears in callback_data, message text, or agent context.
"""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


def _ensure_telegram_mock():
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return
    mod = MagicMock()
    mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
    mod.constants.ParseMode.MARKDOWN = "Markdown"
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.constants.ChatType.GROUP = "group"
    mod.constants.ChatType.SUPERGROUP = "supergroup"
    mod.constants.ChatType.CHANNEL = "channel"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})
    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from gateway.platforms.telegram import TelegramAdapter
from gateway.config import Platform, PlatformConfig


# Real button/markup stubs so we can introspect callback_data (the mocked
# telegram module otherwise returns opaque MagicMocks).
class _Button:
    def __init__(self, text, callback_data=None):
        self.text = text
        self.callback_data = callback_data


class _Markup:
    def __init__(self, rows):
        self.inline_keyboard = rows


def _patch_keyboard():
    return patch.multiple(
        "gateway.platforms.telegram",
        InlineKeyboardButton=_Button,
        InlineKeyboardMarkup=_Markup,
    )


def _make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    adapter._holocron_base_url = "https://holo.test"
    return adapter


def _all_callback_data(markup):
    return [
        btn.callback_data
        for row in markup.inline_keyboard
        for btn in row
        if getattr(btn, "callback_data", None)
    ]


NONCE = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6abcd"


async def _send(adapter, **overrides):
    kw = dict(
        chat_id="12345",
        plan_id="plan-123",
        nonce=NONCE,
        action="Run a shell command on web-01",
        kind="ssh_exec",
        risk="high",
        tier="prod",
        project="wallet-svc",
        commands=["systemctl restart nginx"],
        params={"target_name": "web-01", "command": "systemctl restart nginx"},
        nonce_expires_at="",
    )
    kw.update(overrides)
    mock_msg = MagicMock()
    mock_msg.message_id = 7
    adapter._bot.send_message = AsyncMock(return_value=mock_msg)
    return await adapter.send_plan_approval(**kw)


class TestSendPlanApproval:
    @pytest.mark.asyncio
    async def test_sends_card_and_stashes_nonce_serverside(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            result = await _send(adapter)

        assert result.success is True
        assert result.message_id == "7"
        kwargs = adapter._bot.send_message.call_args[1]
        # Holocron's own rendering is shown; the nonce is not.
        assert "Run a shell command on web-01" in kwargs["text"]
        assert "systemctl restart nginx" in kwargs["text"]
        assert NONCE not in kwargs["text"]
        # The nonce lives ONLY in server-side state.
        assert len(adapter._plan_approvals) == 1
        entry = next(iter(adapter._plan_approvals.values()))
        assert entry["nonce"] == NONCE
        assert entry["plan_id"] == "plan-123"

    @pytest.mark.asyncio
    async def test_nonce_never_in_callback_data(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        markup = adapter._bot.send_message.call_args[1]["reply_markup"]
        datas = _all_callback_data(markup)
        assert datas, "expected approve/deny/explain buttons"
        for d in datas:
            assert NONCE not in d
            assert d.startswith("hpa:")
        assert any(d.startswith("hpa:approve:") for d in datas)
        assert any(d.startswith("hpa:reject:") for d in datas)
        assert any(d.startswith("hpa:explain:") for d in datas)

    @pytest.mark.asyncio
    async def test_requires_plan_id_and_nonce(self):
        adapter = _make_adapter()
        result = await adapter.send_plan_approval(chat_id="1", plan_id="p", nonce="")
        assert result.success is False
        assert not adapter._plan_approvals


def _callback(adapter, data, user_id="12345"):
    query = AsyncMock()
    query.data = data
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_thread_id = None
    query.from_user = MagicMock()
    query.from_user.id = user_id
    query.from_user.first_name = "Owner"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query
    return update, query


def _approval_id(adapter):
    return next(iter(adapter._plan_approvals.keys()))


class TestApprovalCallback:
    @pytest.mark.asyncio
    async def test_approve_posts_nonce_and_clears_state(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=True)

        update, query = _callback(adapter, f"hpa:approve:{aid}")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            await adapter._handle_callback_query(update, MagicMock())

        adapter._post_plan_decision.assert_awaited_once()
        args = adapter._post_plan_decision.call_args
        assert args.args[0] == "plan-123"
        assert args.args[1] == "approve"
        assert args.args[2] == NONCE
        assert aid not in adapter._plan_approvals  # consumed
        query.edit_message_text.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reject_posts_reject(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=True)

        update, query = _callback(adapter, f"hpa:reject:{aid}")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            await adapter._handle_callback_query(update, MagicMock())

        assert adapter._post_plan_decision.call_args.args[1] == "reject"
        assert aid not in adapter._plan_approvals

    @pytest.mark.asyncio
    async def test_unauthorized_user_cannot_actuate(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=True)

        update, query = _callback(adapter, f"hpa:approve:{aid}", user_id="999")
        # Allowlist that does NOT include user 999, and no runner auth.
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "12345"}):
            await adapter._handle_callback_query(update, MagicMock())

        adapter._post_plan_decision.assert_not_awaited()
        assert aid in adapter._plan_approvals  # NOT consumed
        assert "not authorized" in query.answer.call_args[1]["text"].lower()

    @pytest.mark.asyncio
    async def test_explain_shows_detail_without_consuming(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=True)

        update, query = _callback(adapter, f"hpa:explain:{aid}")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            with _patch_keyboard():
                await adapter._handle_callback_query(update, MagicMock())

        adapter._post_plan_decision.assert_not_awaited()
        assert aid in adapter._plan_approvals  # still actionable
        # Explain re-renders with Holocron's content and keeps the buttons.
        edit_kwargs = query.edit_message_text.call_args[1]
        assert "Plan details" in edit_kwargs["text"]
        assert edit_kwargs["reply_markup"] is not None
        assert NONCE not in edit_kwargs["text"]

    @pytest.mark.asyncio
    async def test_unknown_approval_id_is_inert(self):
        adapter = _make_adapter()
        adapter._post_plan_decision = AsyncMock(return_value=True)
        update, query = _callback(adapter, "hpa:approve:does-not-exist")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            await adapter._handle_callback_query(update, MagicMock())
        adapter._post_plan_decision.assert_not_awaited()
        assert "resolved" in query.answer.call_args[1]["text"].lower()

    @pytest.mark.asyncio
    async def test_expired_nonce_not_posted(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter, nonce_expires_at="2000-01-01T00:00:00Z")
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=True)

        update, query = _callback(adapter, f"hpa:approve:{aid}")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            await adapter._handle_callback_query(update, MagicMock())

        adapter._post_plan_decision.assert_not_awaited()
        assert "expired" in query.answer.call_args[1]["text"].lower()

    @pytest.mark.asyncio
    async def test_failed_post_restashes_for_retry(self):
        adapter = _make_adapter()
        with _patch_keyboard():
            await _send(adapter)
        aid = _approval_id(adapter)
        adapter._post_plan_decision = AsyncMock(return_value=False)

        update, query = _callback(adapter, f"hpa:approve:{aid}")
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            await adapter._handle_callback_query(update, MagicMock())

        adapter._post_plan_decision.assert_awaited_once()
        assert aid in adapter._plan_approvals  # re-stashed so owner can retry


class TestPostPlanDecision:
    @pytest.mark.asyncio
    async def test_posts_nonce_to_holocron(self):
        adapter = _make_adapter()

        captured = {}

        class _Resp:
            status_code = 200

        class _Client:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None, headers=None):
                captured["url"] = url
                captured["json"] = json
                return _Resp()

        with patch("httpx.AsyncClient", _Client):
            ok = await adapter._post_plan_decision("plan-9", "approve", NONCE)

        assert ok is True
        assert captured["url"] == "https://holo.test/api/plans/plan-9/approve-nonce"
        assert captured["json"] == {"nonce": NONCE}

    @pytest.mark.asyncio
    async def test_reject_uses_reject_endpoint_with_reason(self):
        adapter = _make_adapter()
        captured = {}

        class _Resp:
            status_code = 200

        class _Client:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None, headers=None):
                captured["url"] = url
                captured["json"] = json
                return _Resp()

        with patch("httpx.AsyncClient", _Client):
            ok = await adapter._post_plan_decision("plan-9", "reject", NONCE, reason="nope")

        assert ok is True
        assert captured["url"].endswith("/reject-nonce")
        assert captured["json"]["reason"] == "nope"

    @pytest.mark.asyncio
    async def test_no_base_url_fails_closed(self):
        adapter = _make_adapter()
        adapter._holocron_base_url = ""
        ok = await adapter._post_plan_decision("p", "approve", NONCE)
        assert ok is False
