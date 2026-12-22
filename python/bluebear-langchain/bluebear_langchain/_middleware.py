from __future__ import annotations

import json
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Any, NotRequired, TypeAlias

from langchain.agents.middleware import AgentMiddleware, AgentState, ToolCallRequest
from langchain.agents.middleware.types import PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import Command

from bluebear_sdk import (
    AsyncSession,
    AsyncToolCall,
    LLMToolUse,
    PreTool,
    PromptDecision,
    Session,
    ToolCall,
    resume_async_session,
    resume_session,
    start_async_session,
    start_session,
)

from ._actions import Action, CallT
from ._results import Result, ShellResult
from ._tool import Tool

logger = logging.getLogger("bluebear_langchain")

_ToolResult: TypeAlias = ToolMessage | Command[Any]
_Post: TypeAlias = Callable[[ToolMessage], ShellResult | Result]


class State(AgentState[Any]):
    # Kept in the checkpoint, so all the runs of a thread are one Bluebear session.
    bluebear_session_id: NotRequired[Annotated[str, PrivateStateAttr]]
    bluebear_prompt_blocked: NotRequired[Annotated[bool, PrivateStateAttr]]


class Middleware(AgentMiddleware[State, Any, Any]):
    """Reports an agent's prompts, LLM turns and tool calls to Bluebear, and applies its decisions.

    `agent` is the name the console shows. `owner_email` is the member a background agent runs for.
    `tools` maps a tool's name to what each call does, `pre`, and how it ended, `post`:

        import bluebear_langchain as bluebear

        bluebear.Middleware(
            "my-agent",
            tools={
                "run": bluebear.Tool(
                    pre=lambda args: bluebear.shell(args["command"]),
                    post=lambda message: bluebear.shell_result(message.text, exit_code=message.artifact),
                ),
                "read": bluebear.Tool(
                    pre=lambda args: bluebear.read_file(args["path"]),
                    post=lambda message: bluebear.result(message.text),
                ),
            },
        )

    A tool that is not in `tools` is reported by name, input and output only, so no policy on commands, files or
    URLs applies to it. Put the middleware last in `middleware=[...]`: it then checks the arguments
    the tool gets.
    """

    state_schema = State

    @property
    def name(self) -> str:
        """LangChain labels traces with it, and rejects two middlewares of the same name."""
        return "Bluebear"

    def __init__(
        self,
        agent: str,
        tools: Mapping[str, Tool],
        *,
        cwd: str | os.PathLike[str] | None = None,
        agent_version: str = "",
        owner_email: str = "",
    ) -> None:
        super().__init__()
        if not agent:
            raise ValueError("agent is required")
        self._agent = agent
        self._agent_version = agent_version
        self._owner_email = owner_email
        self._tools = dict(tools)
        self._cwd = os.getcwd() if cwd is None else cwd
        self._unmapped: set[str] = set()

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: State, runtime: Runtime[Any]) -> dict[str, Any]:
        if "bluebear_session_id" in state:
            session = self._session(state)
        else:
            session = start_session(
                self._agent, self._cwd, agent_version=self._agent_version, owner_email=self._owner_email
            )
        turn = _Turn(session.id)
        for message in _new_prompts(state["messages"]):
            turn.add(message, session.prompt(message.text))
        return turn.update()

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: State, runtime: Runtime[Any]) -> dict[str, Any]:
        if "bluebear_session_id" in state:
            session = self._async_session(state)
        else:
            session = await start_async_session(
                self._agent, self._cwd, agent_version=self._agent_version, owner_email=self._owner_email
            )
        turn = _Turn(session.id)
        for message in _new_prompts(state["messages"]):
            turn.add(message, await session.prompt(message.text))
        return turn.update()

    def after_model(self, state: State, runtime: Runtime[Any]) -> None:
        message = _last_ai_message(state["messages"])
        if message is None:
            return
        session = self._session(state)
        thinking = _thinking(message)
        if thinking:
            session.llm_thinking(thinking)
        session.llm_response(message.text, tool_uses=_tool_uses(message), **_usage(message))

    async def aafter_model(self, state: State, runtime: Runtime[Any]) -> None:
        message = _last_ai_message(state["messages"])
        if message is None:
            return
        session = self._async_session(state)
        thinking = _thinking(message)
        if thinking:
            await session.llm_thinking(thinking)
        await session.llm_response(message.text, tool_uses=_tool_uses(message), **_usage(message))

    def after_agent(self, state: State, runtime: Runtime[Any]) -> None:
        if not state.get("bluebear_prompt_blocked"):
            self._session(state).stop()

    async def aafter_agent(self, state: State, runtime: Runtime[Any]) -> None:
        if not state.get("bluebear_prompt_blocked"):
            await self._async_session(state).stop()

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], _ToolResult]) -> _ToolResult:
        call, post = self._ask(self._session(request.state).pre_tool, request)
        if call.blocked:
            return _blocked(request, call.reason)
        try:
            result = handler(_with_input(request, call))
        except GraphBubbleUp:  # a pause for a human, not a failure
            raise
        except Exception as error:
            call.finished(error=error)
            raise
        context = call.finished(**_outcome(result, post))
        return _with_context(result, context)

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[_ToolResult]]
    ) -> _ToolResult:
        asked, post = self._ask(self._async_session(request.state).pre_tool, request)
        call = await asked
        if call.blocked:
            return _blocked(request, call.reason)
        try:
            result = await handler(_with_input(request, call))
        except GraphBubbleUp:  # a pause for a human, not a failure
            raise
        except Exception as error:
            await call.finished(error=error)
            raise
        context = await call.finished(**_outcome(result, post))
        return _with_context(result, context)

    def _session(self, state: State) -> Session:
        return resume_session(
            self._agent,
            self._cwd,
            state["bluebear_session_id"],
            agent_version=self._agent_version,
            owner_email=self._owner_email,
            model=_model(state),
        )

    def _async_session(self, state: State) -> AsyncSession:
        return resume_async_session(
            self._agent,
            self._cwd,
            state["bluebear_session_id"],
            agent_version=self._agent_version,
            owner_email=self._owner_email,
            model=_model(state),
        )

    def _ask(self, pre_tool: PreTool[CallT], request: ToolCallRequest) -> tuple[CallT, _Post]:
        name, args, call_id = request.tool_call["name"], request.tool_call["args"], request.tool_call["id"]
        tool = self._tools.get(name)
        if tool is None:
            if name not in self._unmapped:
                self._unmapped.add(name)
                logger.warning("The tool %s is not in `tools`, so Bluebear gets only its name, input and output", name)
            return pre_tool.other(name, args, call_id=call_id), _plain_result
        try:
            action = tool.pre(dict(args))
            if not isinstance(action, Action):
                raise TypeError("pre must return an action, such as bluebear.shell(...)")
            return action.ask(pre_tool, name, args, call_id), _checked(tool.post, action.result_type, name)
        except Exception as error:
            # Without the error's text, which can quote the arguments.
            logger.error("`pre` of the tool %s failed, so Bluebear gets only its name, input and output: %s", name, type(error).__name__)
            return pre_tool.other(name, args, call_id=call_id), _plain_result


class _Turn:
    """Collects the decisions on a run's prompts into the state update that opens the run."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._messages: list[AnyMessage] = []
        self._block_reason: str | None = None

    def add(self, message: HumanMessage, decision: PromptDecision) -> None:
        if decision.notice:
            logger.info("Bluebear: %s", decision.notice)
        if decision.blocked:
            # The thread keeps its messages, so the blocked text must not stay for the next run to send.
            self._messages.append(_with_text(message, "[Prompt blocked by Bluebear]"))
            self._block_reason = self._block_reason or decision.reason or "Prompt blocked by Bluebear"
        elif decision.text != message.text:
            self._messages.append(_with_text(message, decision.text))

    def update(self) -> dict[str, Any]:
        blocked = self._block_reason is not None
        update: dict[str, Any] = {"bluebear_session_id": self._session_id, "bluebear_prompt_blocked": blocked}
        if self._block_reason is not None:
            return {**update, "messages": [*self._messages, AIMessage(self._block_reason)], "jump_to": "end"}
        return {**update, "messages": self._messages}


def _new_prompts(messages: list[AnyMessage]) -> list[HumanMessage]:
    prompts: list[HumanMessage] = []
    for message in reversed(messages):
        if isinstance(message, (AIMessage, ToolMessage)):
            break
        if isinstance(message, HumanMessage):
            prompts.insert(0, message)
    return prompts


def _with_text(message: HumanMessage, text: str) -> HumanMessage:
    """Replaces the message's text and keeps its other content, such as images, and its id."""
    if isinstance(message.content, str):
        return message.model_copy(update={"content": text})
    others = [block for block in message.content if isinstance(block, dict) and block.get("type") != "text"]
    return message.model_copy(update={"content": [{"type": "text", "text": text}, *others]})


def _last_ai_message(messages: list[AnyMessage]) -> AIMessage | None:
    return next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)


def _model(state: State) -> str:
    message = _last_ai_message(state["messages"])
    metadata = message.response_metadata if message else {}
    return str(metadata.get("model_name") or metadata.get("model") or "")


def _thinking(message: AIMessage) -> str:
    return "\n".join(block.get("reasoning", "") for block in message.content_blocks if block["type"] == "reasoning")


def _tool_uses(message: AIMessage) -> list[LLMToolUse]:
    return [LLMToolUse(call_id=call["id"] or "", name=call["name"], input=json.dumps(call["args"], default=str)) for call in message.tool_calls]


def _usage(message: AIMessage) -> dict[str, int]:
    usage = message.usage_metadata
    if usage is None:
        return {}
    details = usage.get("input_token_details", {})
    cache_read, cache_creation = details.get("cache_read") or 0, details.get("cache_creation") or 0
    return {
        # LangChain counts the cached tokens as input too; Bluebear counts them apart.
        "input_tokens": max(usage["input_tokens"] - cache_read - cache_creation, 0),
        "output_tokens": usage["output_tokens"],
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_creation,
    }


def _with_input(request: ToolCallRequest, call: ToolCall | AsyncToolCall) -> ToolCallRequest:
    if call.input == request.tool_call["args"]:
        return request
    return request.override(tool_call={**request.tool_call, "args": call.input})


def _blocked(request: ToolCallRequest, reason: str) -> ToolMessage:
    return ToolMessage(
        reason or "Blocked by Bluebear", tool_call_id=request.tool_call["id"], name=request.tool_call["name"], status="error"
    )


def _plain_result(message: ToolMessage) -> Result:
    return Result(message.text, error=None)


def _checked(post: _Post, result_type: type[ShellResult] | type[Result], name: str) -> _Post:
    def checked(message: ToolMessage) -> ShellResult | Result:
        try:
            outcome = post(message)
            if not isinstance(outcome, result_type):
                raise TypeError(f"post must return a {result_type.__name__}")
            return outcome
        except Exception as error:
            # Without the error's text, which can quote the output.
            logger.error("`post` of the tool %s failed, so its output is reported as a success: %s", name, type(error).__name__)
            return _plain_result(message)

    return checked


def _outcome(result: _ToolResult, post: _Post) -> dict[str, Any]:
    """The arguments of `finished`."""
    if not isinstance(result, ToolMessage):
        return {}
    if result.status == "error":  # the tool raised, and LangChain made the error a message
        return {"error": result.text}
    outcome = post(result)
    if isinstance(outcome, ShellResult):
        return {"output": outcome.stdout, "stderr": outcome.stderr, "exit_code": outcome.exit_code}
    return {"output": outcome.output, "error": outcome.error}


def _with_context(result: _ToolResult, context: str) -> _ToolResult:
    if not context or not isinstance(result, ToolMessage):
        return result
    if isinstance(result.content, str):
        return result.model_copy(update={"content": f"{result.content}\n\n{context}"})
    return result.model_copy(update={"content": [*result.content, {"type": "text", "text": context}]})
