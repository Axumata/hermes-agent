"""Tests for the webhook adapter's Holocron plan-approval route mode (HOLO-0001).

A route flagged ``holocron_approval`` turns a ``plan.awaiting_approval`` event
into an interactive approval card on the target platform. The defining property:
it must NOT dispatch to the agent — routing the payload (which carries the
one-time approval nonce) through the agent would hand the agent the very
credential the design keeps away from it.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, SendResult
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH


def _make_adapter(routes, **extra_kw) -> WebhookAdapter:
    extra = {"host": "127.0.0.1", "port": 0, "routes": routes}
    extra.update(extra_kw)
    return WebhookAdapter(PlatformConfig(enabled=True, extra=extra))


def _create_app(adapter: WebhookAdapter) -> web.Application:
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


def _wire_target(adapter: WebhookAdapter, *, home_chat_id="home-1"):
    target = MagicMock()
    target.send_plan_approval = AsyncMock(return_value=SendResult(success=True))
    runner = MagicMock()
    runner.adapters = {Platform.TELEGRAM: target}
    runner.config.get_home_channel.return_value = (
        MagicMock(chat_id=home_chat_id) if home_chat_id else None
    )
    adapter.gateway_runner = runner
    return target


NONCE = "deadbeef" * 8
_PAYLOAD = {
    "kind": "plan.awaiting_approval",
    "data": {
        "plan_id": "plan-42",
        "kind": "ssh_exec",
        "risk": "high",
        "tier": "prod",
        "project": "wallet",
        "action": "Run a shell command on web-01",
        "params": {"command": "reboot"},
        "commands": ["reboot"],
        "nonce": NONCE,
        "nonce_expires_at": "2099-01-01T00:00:00Z",
    },
}


def _route():
    return {
        "holocron-plans": {
            "secret": _INSECURE_NO_AUTH,
            "holocron_approval": True,
            "deliver": "telegram",
            "events": ["plan.awaiting_approval"],
        }
    }


class TestPlanApprovalRoute:
    @pytest.mark.asyncio
    async def test_delivers_card_without_invoking_agent(self):
        adapter = _make_adapter(_route())
        target = _wire_target(adapter)

        agent_calls: list[MessageEvent] = []

        async def _capture(event):
            agent_calls.append(event)

        adapter.handle_message = _capture

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/holocron-plans",
                data=json.dumps(_PAYLOAD).encode(),
                headers={"Content-Type": "application/json", "X-GitHub-Delivery": "d1"},
            )
            assert resp.status == 200
            assert (await resp.json())["status"] == "delivered"

        await asyncio.sleep(0.05)
        # The agent is never invoked — the nonce never enters agent context.
        assert agent_calls == []

        target.send_plan_approval.assert_awaited_once()
        kwargs = target.send_plan_approval.await_args.kwargs
        assert kwargs["plan_id"] == "plan-42"
        assert kwargs["nonce"] == NONCE
        assert kwargs["action"] == "Run a shell command on web-01"
        # chat defaults to the home channel
        assert target.send_plan_approval.await_args.args[0] == "home-1"

    @pytest.mark.asyncio
    async def test_bearer_auth_required(self):
        # A real secret (not INSECURE) — a request without the bearer is rejected.
        routes = _route()
        routes["holocron-plans"]["secret"] = "shh"
        adapter = _make_adapter(routes)
        _wire_target(adapter)

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            bad = await cli.post(
                "/webhooks/holocron-plans",
                data=json.dumps(_PAYLOAD).encode(),
                headers={"Content-Type": "application/json", "X-GitHub-Delivery": "d2"},
            )
            assert bad.status == 401

            good = await cli.post(
                "/webhooks/holocron-plans",
                data=json.dumps(_PAYLOAD).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer shh",
                    "X-GitHub-Delivery": "d3",
                },
            )
            assert good.status == 200

    @pytest.mark.asyncio
    async def test_missing_nonce_is_rejected(self):
        adapter = _make_adapter(_route())
        _wire_target(adapter)

        payload = json.loads(json.dumps(_PAYLOAD))
        payload["data"].pop("nonce")

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/holocron-plans",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "X-GitHub-Delivery": "d4"},
            )
            assert resp.status == 502
