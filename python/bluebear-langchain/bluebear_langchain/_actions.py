"""What a tool call does, in the terms Bluebear's policies use, whatever the agent's tool is called."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

from bluebear_sdk import FileReplacement, PreTool, ToolCategory

from ._results import Result, ResultT, ShellResult

CallT = TypeVar("CallT")


class _Ask(Protocol):
    def __call__(self, pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT: ...


@dataclass(frozen=True)
class Action(Generic[ResultT]):
    """What a tool call does. `ResultT` is what the tool's `post` must return for it."""

    ask: _Ask
    result_type: type[ResultT]


def shell(command: str, *, cwd: str | os.PathLike[str] = "", timeout_ms: int = 0, is_background: bool = False) -> Action[ShellResult]:
    """`cwd` is the middleware's when not given."""

    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.shell(
            name, input, command, cwd=cwd, timeout_ms=timeout_ms, is_background=is_background, call_id=call_id
        )

    return Action(ask, ShellResult)


def read_file(path: str | os.PathLike[str], *, offset: int = 0, limit: int = 0) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.read_file(name, input, path, offset=offset, limit=limit, call_id=call_id)

    return Action(ask, Result)


def write_file(path: str | os.PathLike[str], content: str) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.write_file(name, input, path, content, call_id=call_id)

    return Action(ask, Result)


def edit_file(path: str | os.PathLike[str], replacements: Sequence[FileReplacement]) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.edit_file(name, input, path, replacements, call_id=call_id)

    return Action(ask, Result)


def delete_file(path: str | os.PathLike[str]) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.delete_file(name, input, path, call_id=call_id)

    return Action(ask, Result)


def web_fetch(url: str, *, method: str = "", body: str = "") -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.web_fetch(name, input, url, method=method, body=body, call_id=call_id)

    return Action(ask, Result)


def web_search(query: str) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.web_search(name, input, query, call_id=call_id)

    return Action(ask, Result)


def mcp(server: str, tool: str) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.mcp(name, input, server, tool, call_id=call_id)

    return Action(ask, Result)


def subagent(prompt: str, *, type: str = "") -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.subagent(name, input, prompt, type=type, call_id=call_id)

    return Action(ask, Result)


def skill(skill: str) -> Action[Result]:
    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.skill(name, input, skill, call_id=call_id)

    return Action(ask, Result)


def other(*, category: ToolCategory = "TOOL_CATEGORY_OTHER") -> Action[Result]:
    """For any other tool. No policy on commands, files or URLs applies to it."""

    def ask(pre_tool: PreTool[CallT], name: str, input: Mapping[str, Any], call_id: str | None) -> CallT:
        return pre_tool.other(name, input, category=category, call_id=call_id)

    return Action(ask, Result)
