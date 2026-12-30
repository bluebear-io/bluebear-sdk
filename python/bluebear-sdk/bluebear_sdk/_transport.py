"""Runs `bluebear hook native <event>` for each hook.

Any failure is logged and answered with an empty response, which lets the agent go on: Bluebear
must never break the agent it watches.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import subprocess
from typing import Any, cast

from .generated.types import EventType, NativeHook, NativeHookResponse

logger = logging.getLogger("bluebear_sdk")

BINARY = "bluebear"

# A prompt or a tool call can wait for a human's approval, for which the handler allows 11 minutes.
_DECISION_TIMEOUT_SECONDS = 12 * 60
_REPORT_TIMEOUT_SECONDS = 30
_DECISION_EVENTS: frozenset[EventType] = frozenset({"EVENT_TYPE_PROMPT", "EVENT_TYPE_PRE_TOOL_CALL"})

_HOOK_NAMES: dict[EventType, str] = {
    "EVENT_TYPE_SESSION_START": "SessionStart",
    "EVENT_TYPE_SESSION_END": "SessionEnd",
    "EVENT_TYPE_PROMPT": "Prompt",
    "EVENT_TYPE_PRE_TOOL_CALL": "PreToolCall",
    "EVENT_TYPE_POST_TOOL_CALL": "PostToolCall",
    "EVENT_TYPE_POST_TOOL_CALL_FAILURE": "PostToolCallFailure",
    "EVENT_TYPE_STOP": "Stop",
    "EVENT_TYPE_LLM_THINKING": "LLMThinking",
    "EVENT_TYPE_LLM_RESPONSE": "LLMResponse",
}


_SANDBOX_RESULT_HOOK_NAME = "LangchainSandboxResult"


def send(hook: NativeHook) -> NativeHookResponse:
    try:
        completed = subprocess.run(
            _command(hook),
            input=_encode(hook),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_timeout(hook),
            check=False,
        )
        return _decode(completed.returncode, completed.stdout)
    except Exception as error:
        return _fail_open(hook, error)


async def asend(hook: NativeHook) -> NativeHookResponse:
    try:
        process = await asyncio.create_subprocess_exec(
            *_command(hook),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(_encode(hook)), _timeout(hook))
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        return _decode(process.returncode, stdout)
    except Exception as error:
        return _fail_open(hook, error)


def _command(hook: NativeHook) -> list[str]:
    binary = shutil.which(BINARY)
    if not binary:
        raise FileNotFoundError("the Bluebear handler is not installed")
    return [binary, "hook", "native", _name(hook)]


def _name(hook: NativeHook) -> str:
    if "langchain_sandbox_result" in hook:
        return _SANDBOX_RESULT_HOOK_NAME
    return _HOOK_NAMES[hook["event"]["event_type"]]


def _encode(hook: NativeHook) -> bytes:
    # "replace": the handler rejects a hook with a lone surrogate, which Python strings can hold.
    return json.dumps(_without_defaults(hook), ensure_ascii=False).encode("utf-8", "replace")


def _without_defaults(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_defaults(item) for key, item in value.items() if item or isinstance(item, dict)}
    if isinstance(value, list):
        return [_without_defaults(item) for item in value]
    return value


def _timeout(hook: NativeHook) -> int:
    return _DECISION_TIMEOUT_SECONDS if hook["event"]["event_type"] in _DECISION_EVENTS else _REPORT_TIMEOUT_SECONDS


def _decode(returncode: int | None, stdout: bytes) -> NativeHookResponse:
    if returncode != 0:
        raise RuntimeError(f"the Bluebear handler exited with {returncode}")
    response = json.loads(stdout)
    if not isinstance(response, dict):
        raise ValueError("the Bluebear handler did not answer with a JSON object")
    return cast(NativeHookResponse, response)


def _fail_open(hook: NativeHook, error: Exception) -> NativeHookResponse:
    # Without the traceback: a JSON error holds the handler's answer, which can quote the prompt.
    logger.error("Bluebear did not check %s: %s: %s", _name(hook), type(error).__name__, error)
    return {}
