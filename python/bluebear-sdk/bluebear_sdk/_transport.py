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


def send(hook: NativeHook) -> NativeHookResponse:
    event_type = hook["event"]["event_type"]
    try:
        completed = subprocess.run(
            _command(event_type),
            input=_encode(hook),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_timeout(event_type),
            check=False,
        )
        return _decode(completed.returncode, completed.stdout)
    except Exception as error:
        return _fail_open(event_type, error)


async def asend(hook: NativeHook) -> NativeHookResponse:
    event_type = hook["event"]["event_type"]
    try:
        process = await asyncio.create_subprocess_exec(
            *_command(event_type),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(_encode(hook)), _timeout(event_type))
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        return _decode(process.returncode, stdout)
    except Exception as error:
        return _fail_open(event_type, error)


def _command(event_type: EventType) -> list[str]:
    binary = shutil.which(BINARY)
    if not binary:
        raise FileNotFoundError("the Bluebear handler is not installed")
    return [binary, "hook", "native", _HOOK_NAMES[event_type]]


def _encode(hook: NativeHook) -> bytes:
    # "replace": the handler rejects a hook with a lone surrogate, which Python strings can hold.
    return json.dumps(_without_defaults(hook), ensure_ascii=False).encode("utf-8", "replace")


def _without_defaults(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_defaults(item) for key, item in value.items() if item or isinstance(item, dict)}
    if isinstance(value, list):
        return [_without_defaults(item) for item in value]
    return value


def _timeout(event_type: EventType) -> int:
    return _DECISION_TIMEOUT_SECONDS if event_type in _DECISION_EVENTS else _REPORT_TIMEOUT_SECONDS


def _decode(returncode: int | None, stdout: bytes) -> NativeHookResponse:
    if returncode != 0:
        raise RuntimeError(f"the Bluebear handler exited with {returncode}")
    response = json.loads(stdout)
    if not isinstance(response, dict):
        raise ValueError("the Bluebear handler did not answer with a JSON object")
    return cast(NativeHookResponse, response)


def _fail_open(event_type: EventType, error: Exception) -> NativeHookResponse:
    # Without the traceback: a JSON error holds the handler's answer, which can quote the prompt.
    logger.error("Bluebear did not check %s, so the agent goes on: %s: %s", _HOOK_NAMES[event_type], type(error).__name__, error)
    return {}
