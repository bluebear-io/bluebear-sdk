from __future__ import annotations

import copy
import json
import logging
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, TypeVar

from . import _transport as transport
from ._context import SessionContext
from .generated.types import (
    Event,
    FileEdit,
    FileOp,
    FileRead,
    FileReplacement,
    NativeHook,
    NativeHookResponse,
    LangchainSandboxMode,
    ShellCall,
    SubagentCall,
    Tool,
    ToolCategory,
    WebCall,
)

logger = logging.getLogger("bluebear_sdk")

CallT = TypeVar("CallT")

# The handler rejects these without their details, which their own functions ask for.
_DETAILED_CATEGORIES: frozenset[ToolCategory] = frozenset(
    {
        "TOOL_CATEGORY_SHELL",
        "TOOL_CATEGORY_FILE_READ",
        "TOOL_CATEGORY_FILE_WRITE",
        "TOOL_CATEGORY_FILE_EDIT",
        "TOOL_CATEGORY_FILE_DELETE",
        "TOOL_CATEGORY_MCP",
    }
)


class PreTool(Generic[CallT]):
    """Asks Bluebear about a tool call before it runs. Call the function that says what the tool does.

    Each takes the call as the model made it, `name` and `input`, then what it does in the terms
    Bluebear's policies use: `pre_tool.shell("run", {"cmd": "ls"}, "ls")`. Relative paths are read
    against the session's directory. `call_id` is the model's id for the call, generated when not given.
    """

    def __init__(self, context: SessionContext, ask: Callable[[NativeHook, Mapping[str, Any]], CallT]) -> None:
        self._context = context
        self._ask = ask

    def shell(
        self,
        name: str,
        input: Mapping[str, Any],
        command: str,
        *,
        cwd: str | os.PathLike[str] = "",
        timeout_ms: int = 0,
        is_background: bool = False,
        call_id: str | None = None,
    ) -> CallT:
        """`cwd` is the session's directory when not given."""
        if not isinstance(command, str):
            raise TypeError("command must be a string")
        shell: ShellCall = {"command": command, "timeout_ms": timeout_ms, "is_background": is_background}
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_SHELL", "shell": shell}, cwd)

    def read_file(
        self,
        name: str,
        input: Mapping[str, Any],
        path: str | os.PathLike[str],
        *,
        offset: int = 0,
        limit: int = 0,
        call_id: str | None = None,
    ) -> CallT:
        read: FileRead = {"path": self._context.path(path), "offset": offset, "limit": limit}
        return self._file(name, input, call_id, "TOOL_CATEGORY_FILE_READ", {"read": read})

    def write_file(
        self, name: str, input: Mapping[str, Any], path: str | os.PathLike[str], content: str, *, call_id: str | None = None
    ) -> CallT:
        return self._file(name, input, call_id, "TOOL_CATEGORY_FILE_WRITE", {"write": {"path": self._context.path(path), "content": content}})

    def edit_file(
        self,
        name: str,
        input: Mapping[str, Any],
        path: str | os.PathLike[str],
        replacements: Sequence[FileReplacement],
        *,
        call_id: str | None = None,
    ) -> CallT:
        for replacement in replacements:
            unknown = replacement.keys() - FileReplacement.__annotations__.keys()
            if unknown:
                raise ValueError(f"a replacement has old_string, new_string and replace_all, not {sorted(unknown)}")
        edit: FileEdit = {"path": self._context.path(path), "replacements": list(replacements)}
        return self._file(name, input, call_id, "TOOL_CATEGORY_FILE_EDIT", {"edit": edit})

    def delete_file(
        self, name: str, input: Mapping[str, Any], path: str | os.PathLike[str], *, call_id: str | None = None
    ) -> CallT:
        return self._file(name, input, call_id, "TOOL_CATEGORY_FILE_DELETE", {"delete": {"path": self._context.path(path)}})

    def web_fetch(
        self,
        name: str,
        input: Mapping[str, Any],
        url: str,
        *,
        method: str = "",
        body: str = "",
        call_id: str | None = None,
    ) -> CallT:
        call: WebCall = {"url": url, "method": method, "body": body}
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_WEB_FETCH", "web": {"calls": [call]}})

    def web_search(self, name: str, input: Mapping[str, Any], query: str, *, call_id: str | None = None) -> CallT:
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_WEB_SEARCH", "web": {"calls": [{"query": query}]}})

    def mcp(self, name: str, input: Mapping[str, Any], server: str, tool: str, *, call_id: str | None = None) -> CallT:
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_MCP", "mcp": {"server": server, "tool": tool}})

    def subagent(
        self, name: str, input: Mapping[str, Any], prompt: str, *, type: str = "", call_id: str | None = None
    ) -> CallT:
        subagent: SubagentCall = {"type": type, "prompt": prompt}
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_SUBAGENT", "subagent": subagent})

    def skill(self, name: str, input: Mapping[str, Any], skill: str, *, call_id: str | None = None) -> CallT:
        return self._tool(name, input, call_id, {"category": "TOOL_CATEGORY_SKILL", "skill": {"name": skill}})

    def other(
        self,
        name: str,
        input: Mapping[str, Any],
        *,
        category: ToolCategory = "TOOL_CATEGORY_OTHER",
        call_id: str | None = None,
    ) -> CallT:
        """For any other tool. No policy on commands, files or URLs applies to it."""
        if category in _DETAILED_CATEGORIES:
            raise ValueError(f"{category} has its own function")
        return self._tool(name, input, call_id, {"category": category})

    def _file(self, name: str, input: Mapping[str, Any], call_id: str | None, category: ToolCategory, op: FileOp) -> CallT:
        return self._tool(name, input, call_id, {"category": category, "files": {"ops": [op]}})

    def _tool(
        self, name: str, input: Mapping[str, Any], call_id: str | None, tool: Tool, cwd: str | os.PathLike[str] = ""
    ) -> CallT:
        tool["call_id"] = call_id or str(uuid.uuid4())
        tool["raw"] = {"name": name, "input": _json(dict(input))}
        event: Event = {"tool": tool, "working_directory": self._context.path(cwd)}
        return self._ask(self._context.hook("EVENT_TYPE_PRE_TOOL_CALL", event), input)


class _ToolCallBase:
    def __init__(
        self, context: SessionContext, hook: NativeHook, input: Mapping[str, Any], response: NativeHookResponse
    ) -> None:
        self._context = context
        self._event = hook["event"]
        self.id = self._event["tool"]["call_id"]
        self.blocked = response.get("block", False)
        self.reason = response.get("reason", "")
        self.langchain_sandbox_mode: LangchainSandboxMode | None = response.get("langchain_sandbox_mode")
        """Set on a blocked shell command that policy sends to a LangChain sandbox: run it there, not on this machine."""
        self.command = self._event["tool"].get("shell", {}).get("command", "")
        """The shell command Bluebear was asked about. Empty for a call that is not a shell command."""
        self.input: dict[str, Any] = _updated_input(response) or dict(input)
        """The input to run the tool with: the agent's, or Bluebear's version of it."""

    def _finished(
        self, output: Any, error: str | BaseException | None, stderr: str, exit_code: int, duration_ms: int
    ) -> NativeHook:
        tool = copy.deepcopy(self._event["tool"])
        event: Event = {
            "tool": tool,
            # The session can be on a later prompt by now.
            "prompt_id": self._event["prompt_id"],
            "working_directory": self._event["working_directory"],
            "duration_ms": duration_ms,
        }
        if error is not None:
            tool["raw"]["output"] = _json(str(error))
        elif "shell" in tool:
            stdout = output if isinstance(output, str) else _json(output)
            tool["raw"]["output"] = _json({"stdout": stdout, "stderr": stderr, "exit_code": exit_code})
            # exit_code is an int32 on the wire, and Windows exit codes are unsigned.
            tool["shell"].update({"stdout": stdout, "stderr": stderr, "exit_code": (exit_code + 2**31) % 2**32 - 2**31})
        else:
            tool["raw"]["output"] = _json(output)
        if error is not None or exit_code != 0:
            tool["status"] = "TOOL_STATUS_FAILED"
            return self._context.hook("EVENT_TYPE_POST_TOOL_CALL_FAILURE", event)
        tool["status"] = "TOOL_STATUS_SUCCEEDED"
        text = output if isinstance(output, str) else _json(output)
        for op in tool.get("files", {}).get("ops", []):
            if "read" in op:
                op["read"]["content"] = text
            if "write" in op:
                op["write"]["applied"] = True
            if "edit" in op:
                op["edit"]["applied"] = True
            if "delete" in op:
                op["delete"]["applied"] = True
        for call in tool.get("web", {}).get("calls", []):
            call["content"] = text
        if "subagent" in tool:
            tool["subagent"]["result"] = text
        return self._context.hook("EVENT_TYPE_POST_TOOL_CALL", event)


class ToolCall(_ToolCallBase):
    """A tool call Bluebear was asked about. Unless `blocked`, run the tool with `input`, then report how it ended."""

    def finished(
        self,
        output: Any = "",
        *,
        error: str | BaseException | None = None,
        stderr: str = "",
        exit_code: int = 0,
        duration_ms: int = 0,
    ) -> str:
        """Reports the tool's output, or the `error` that stopped it. `stderr` and `exit_code` are a shell command's.

        Returns text to add to what the model reads after the tool's result, usually empty.
        """
        response = transport.send(self._finished(output, error, stderr, exit_code, duration_ms))
        return response.get("additional_context", "")


class AsyncToolCall(_ToolCallBase):
    """The async form of `ToolCall`."""

    async def finished(
        self,
        output: Any = "",
        *,
        error: str | BaseException | None = None,
        stderr: str = "",
        exit_code: int = 0,
        duration_ms: int = 0,
    ) -> str:
        response = await transport.asend(self._finished(output, error, stderr, exit_code, duration_ms))
        return response.get("additional_context", "")


def _updated_input(response: NativeHookResponse) -> dict[str, Any] | None:
    text = response.get("updated_input")
    if not text:
        return None
    try:
        updated = json.loads(text)
    except ValueError:
        updated = None
    if not isinstance(updated, dict):
        logger.error("Bluebear's version of a tool input is not a JSON object, so the tool runs with the agent's")
        return None
    return updated


def _json(value: Any) -> str:
    return json.dumps(value, default=str)
