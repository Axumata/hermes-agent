"""The built-in ``tool_compression`` auxiliary role.

The role backs the optional LLM mode of the proactive tool-result prune
(``compression.proactive_prune_llm``): a cheap-model summarization task that
fires far more often than full compression on much smaller inputs. These
tests pin its registration in the built-in task registry (``_AUX_TASKS`` +
``DEFAULT_CONFIG["auxiliary"]``) and that it resolves through the same
generic ``auxiliary.<task>`` plumbing as every other role — config
provider/model routing, ``key_env`` environment bridging, and per-task
timeout resolution.
"""

from __future__ import annotations

import os
from unittest.mock import patch

from agent.auxiliary_client import (
    _get_task_timeout,
    _resolve_task_provider_model,
)
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.main import _AUX_TASKS


def _patch_config(monkeypatch, task_cfg: dict) -> None:
    """Route the read-only config loader at a fixture auxiliary block."""
    from hermes_cli import config as config_mod

    monkeypatch.setattr(
        config_mod,
        "load_config_readonly",
        lambda: {"auxiliary": {"tool_compression": dict(task_cfg)}},
    )


def test_registered_as_builtin_aux_task():
    keys = [key for key, _name, _desc in _AUX_TASKS]
    assert "tool_compression" in keys
    # The role sits next to the compression role it complements, so the
    # "Configure auxiliary models..." picker groups the two summarizers.
    assert keys.index("tool_compression") == keys.index("compression") + 1


def test_default_config_block_is_vendor_neutral():
    block = DEFAULT_CONFIG["auxiliary"]["tool_compression"]
    # "auto" defers to the shared auxiliary auto-chain (which prefers a cheap
    # model); core ships no vendor- or deployment-specific pin of its own.
    assert block["provider"] == "auto"
    assert block["model"] == ""
    assert block["base_url"] == ""
    assert block["api_key"] == ""
    assert block["timeout"] == 60
    assert block["extra_body"] == {}
    assert block["reasoning_effort"] == ""


def test_config_provider_model_routing(monkeypatch):
    _patch_config(
        monkeypatch,
        {"provider": "openrouter", "model": "vendor/cheap-model"},
    )
    provider, model, base_url, api_key, api_mode = _resolve_task_provider_model(
        "tool_compression"
    )
    assert provider == "openrouter"
    assert model == "vendor/cheap-model"
    assert not base_url
    assert api_mode is None


def test_key_env_bridging(monkeypatch):
    _patch_config(
        monkeypatch,
        {
            "base_url": "http://localhost:1234/v1",
            "model": "local-model",
            "key_env": "TOOL_COMPRESSION_TEST_KEY",
        },
    )
    with patch.dict(os.environ, {"TOOL_COMPRESSION_TEST_KEY": "sekret-from-env"}):
        _provider, model, base_url, api_key, _api_mode = _resolve_task_provider_model(
            "tool_compression"
        )
    assert model == "local-model"
    assert base_url == "http://localhost:1234/v1"
    assert api_key == "sekret-from-env"


def test_timeout_resolution(monkeypatch):
    _patch_config(monkeypatch, {"timeout": 25})
    assert _get_task_timeout("tool_compression") == 25.0
