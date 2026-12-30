from __future__ import annotations

import os
import uuid
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _transport as transport
from ._context import SessionContext
from ._tools import AsyncToolCall, PreTool, ToolCall
from .generated.types import LLMToolUse, NativeHook, NativeHookResponse


def start_session(
    agent: str,
    cwd: str | os.PathLike[str],
    *,
    agent_version: str = "",
    owner_email: str = "",
    session_id: str | None = None,
    model: str = "",
) -> Session:
    """Starts a conversation and reports it to the Bluebear handler on this machine.

    `agent` is the name the console shows. `owner_email` is the member a background agent runs for.
    `session_id` is generated when not given.
    """
    context = _context(agent, cwd, session_id or str(uuid.uuid4()), agent_version, owner_email, model)
    transport.send(context.hook("EVENT_TYPE_SESSION_START"))
    return Session(context)


def resume_session(
    agent: str,
    cwd: str | os.PathLike[str],
    session_id: str,
    *,
    agent_version: str = "",
    owner_email: str = "",
    model: str = "",
    prompt_id: str = "",
    subagent_id: str = "",
    parent_subagent_id: str = "",
    has_langchain_sandbox: bool = False,
) -> Session:
    """Returns a session that was already started, here or in another process.

    `prompt_id` is the session's `prompt_id` after its last prompt; when not given, the handler uses
    the session's open prompt. For a subagent, `session_id` and `agent` are the main agent's,
    `subagent_id` is any unique id, and `parent_subagent_id` is the subagent that started it, if any.
    Set `has_langchain_sandbox` when the agent runs each call's `langchain_sandbox_command` in a LangChain
    sandbox and reports it with `langchain_sandbox_finished`. Without it, such calls are only blocked.
    """
    return Session(_context(agent, cwd, session_id, agent_version, owner_email, model, prompt_id, subagent_id, parent_subagent_id, has_langchain_sandbox))


async def start_async_session(
    agent: str,
    cwd: str | os.PathLike[str],
    *,
    agent_version: str = "",
    owner_email: str = "",
    session_id: str | None = None,
    model: str = "",
) -> AsyncSession:
    """The async form of `start_session`."""
    context = _context(agent, cwd, session_id or str(uuid.uuid4()), agent_version, owner_email, model)
    await transport.asend(context.hook("EVENT_TYPE_SESSION_START"))
    return AsyncSession(context)


def resume_async_session(
    agent: str,
    cwd: str | os.PathLike[str],
    session_id: str,
    *,
    agent_version: str = "",
    owner_email: str = "",
    model: str = "",
    prompt_id: str = "",
    subagent_id: str = "",
    parent_subagent_id: str = "",
    has_langchain_sandbox: bool = False,
) -> AsyncSession:
    """The async form of `resume_session`. It sends nothing, so there is nothing to await."""
    return AsyncSession(_context(agent, cwd, session_id, agent_version, owner_email, model, prompt_id, subagent_id, parent_subagent_id, has_langchain_sandbox))


def _context(
    agent: str,
    cwd: str | os.PathLike[str],
    session_id: str,
    agent_version: str,
    owner_email: str,
    model: str,
    prompt_id: str = "",
    subagent_id: str = "",
    parent_subagent_id: str = "",
    has_langchain_sandbox: bool = False,
) -> SessionContext:
    if not agent:
        raise ValueError("agent is required")
    return SessionContext(
        agent=agent,
        agent_version=agent_version,
        owner_email=owner_email,
        session_id=session_id,
        cwd=os.path.abspath(cwd),
        model=model,
        prompt_id=prompt_id,
        subagent_id=subagent_id,
        parent_subagent_id=parent_subagent_id,
        has_langchain_sandbox=has_langchain_sandbox,
    )


@dataclass(frozen=True)
class PromptDecision:
    blocked: bool
    reason: str
    text: str
    """The prompt to send to the model: the user's, or Bluebear's version of it."""
    notice: str
    """Shown to the user when not empty."""


class _SessionBase:
    def __init__(self, context: SessionContext) -> None:
        self._context = context
        self.id = context.session_id

    @property
    def prompt_id(self) -> str:
        """The id of the last prompt, which what follows is reported under."""
        return self._context.prompt_id

    def _prompt(self, text: str) -> NativeHook:
        return self._context.hook("EVENT_TYPE_PROMPT", {"prompt": text})

    def _llm_thinking(self, text: str) -> NativeHook:
        return self._context.hook("EVENT_TYPE_LLM_THINKING", {"llm_thinking": text})

    def _llm_response(
        self,
        text: str,
        tool_uses: Sequence[LLMToolUse],
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_creation_tokens: int,
    ) -> NativeHook:
        return self._context.hook(
            "EVENT_TYPE_LLM_RESPONSE",
            {
                "llm_response": text,
                "llm_tool_uses": list(tool_uses),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_creation_tokens": cache_creation_tokens,
            },
        )


class Session(_SessionBase):
    def __init__(self, context: SessionContext) -> None:
        super().__init__(context)
        self.pre_tool: PreTool[ToolCall] = PreTool(context, self._ask)

    def end(self) -> None:
        transport.send(self._context.hook("EVENT_TYPE_SESSION_END"))

    def stop(self, reason: str = "") -> None:
        """Reports that the agent finished answering the prompt, or why it stopped before that."""
        transport.send(self._context.hook("EVENT_TYPE_STOP", {"stop_reason": reason}))

    def prompt(self, text: str) -> PromptDecision:
        self._context.prompt_id = str(uuid.uuid4())
        response = transport.send(self._prompt(text))
        rewritten = response.get("updated_prompt")
        if not rewritten:
            return _prompt_decision(text, response, "")
        return _prompt_decision(rewritten, transport.send(self._prompt(rewritten)), response.get("notice", ""))

    def llm_thinking(self, text: str) -> None:
        transport.send(self._llm_thinking(text))

    def llm_response(
        self,
        text: str,
        *,
        tool_uses: Sequence[LLMToolUse] = (),
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> None:
        transport.send(
            self._llm_response(text, tool_uses, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens)
        )

    def _ask(self, hook: NativeHook, input: Mapping[str, Any]) -> ToolCall:
        return ToolCall(self._context, hook, input, transport.send(hook))


class AsyncSession(_SessionBase):
    """The async form of `Session`."""

    def __init__(self, context: SessionContext) -> None:
        super().__init__(context)
        self.pre_tool: PreTool[Awaitable[AsyncToolCall]] = PreTool(context, self._ask)

    async def end(self) -> None:
        await transport.asend(self._context.hook("EVENT_TYPE_SESSION_END"))

    async def stop(self, reason: str = "") -> None:
        """Reports that the agent finished answering the prompt, or why it stopped before that."""
        await transport.asend(self._context.hook("EVENT_TYPE_STOP", {"stop_reason": reason}))

    async def prompt(self, text: str) -> PromptDecision:
        self._context.prompt_id = str(uuid.uuid4())
        response = await transport.asend(self._prompt(text))
        rewritten = response.get("updated_prompt")
        if not rewritten:
            return _prompt_decision(text, response, "")
        return _prompt_decision(rewritten, await transport.asend(self._prompt(rewritten)), response.get("notice", ""))

    async def llm_thinking(self, text: str) -> None:
        await transport.asend(self._llm_thinking(text))

    async def llm_response(
        self,
        text: str,
        *,
        tool_uses: Sequence[LLMToolUse] = (),
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> None:
        await transport.asend(
            self._llm_response(text, tool_uses, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens)
        )

    async def _ask(self, hook: NativeHook, input: Mapping[str, Any]) -> AsyncToolCall:
        return AsyncToolCall(self._context, hook, input, await transport.asend(hook))


def _prompt_decision(text: str, response: NativeHookResponse, notice: str) -> PromptDecision:
    return PromptDecision(
        blocked=response.get("block", False),
        reason=response.get("reason", ""),
        text=text,
        notice=notice or response.get("notice", ""),
    )
