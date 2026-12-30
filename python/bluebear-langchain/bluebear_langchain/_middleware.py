from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any, Literal, NotRequired, TypeAlias, TypedDict, cast

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, ToolCallRequest
from langchain.agents.middleware.types import PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp, GraphInterrupt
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

class _Run(TypedDict):
    """Who and what a run's events are reported as."""

    agent: str
    agent_version: str
    owner_email: str
    session_id: str
    prompt_id: str
    prompt_blocked: bool
    subagent_id: str
    parent_subagent_id: str


class State(AgentState[Any]):
    # Kept in the checkpoint, so all the runs of a thread are one Bluebear session.
    bluebear_run: NotRequired[Annotated[_Run, PrivateStateAttr]]


# The run whose tool is executing. An agent that starts inside the tool is its subagent.
_outer_run: ContextVar[_Run | None] = ContextVar("bluebear_outer_run", default=None)


class Middleware(AgentMiddleware[State, Any, Any]):
    """Reports an agent's prompts, LLM turns and tool calls to Bluebear, and applies its decisions.

    `agent` is the name the console shows. `owner_email` is the member a background agent runs for. To
    set it for one run, pass `{"configurable": {"bluebear_owner_email": ...}}` as the run's config.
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

    `langchain_sandbox` runs a shell command in a LangChain sandbox and returns its result. The
    middleware calls it for a command that policy sends to a sandbox, with that command wrapped to run
    under Bluebear's rules, and gives the model its output. The tool then runs too only if policy asks to
    verify the command, and it succeeded in the sandbox and broke no rule. Without `langchain_sandbox`,
    or when it raises, such a command is blocked. The sandbox must have tuxblock at
    /usr/local/bin/tuxblock and run commands as root in a directory that a normal user owns: the command
    runs as that user. Its stdout must keep the last 20,000 characters, where Bluebear's report is.

    An agent that a tool runs, with a middleware of its own, is reported as a subagent in the session
    of the agent that called the tool.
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
        langchain_sandbox: Callable[[str], ShellResult] | None = None,
    ) -> None:
        super().__init__()
        if not agent:
            raise ValueError("agent is required")
        self._agent = agent
        self._agent_version = agent_version
        self._owner_email = owner_email
        self._tools = dict(tools)
        self._langchain_sandbox = langchain_sandbox
        self._cwd = os.getcwd() if cwd is None else cwd
        self._unmapped: set[str] = set()

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: State, runtime: Runtime[Any]) -> dict[str, Any]:
        outer = _outer_run.get()
        if outer is not None:
            return {"bluebear_run": _subagent_run(outer)}
        owner_email = self._run_owner()
        previous = _previous_run(state)
        if previous is not None:
            session = self._session(state, {**previous, "owner_email": owner_email})
        else:
            session = start_session(self._agent, self._cwd, agent_version=self._agent_version, owner_email=owner_email)
        prompts = _Prompts()
        for message in _new_prompts(state["messages"]):
            prompts.add(message, session.prompt(message.text))
        return prompts.update(self._new_run(session.id, session.prompt_id, owner_email))

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: State, runtime: Runtime[Any]) -> dict[str, Any]:
        outer = _outer_run.get()
        if outer is not None:
            return {"bluebear_run": _subagent_run(outer)}
        owner_email = self._run_owner()
        previous = _previous_run(state)
        if previous is not None:
            session = self._async_session(state, {**previous, "owner_email": owner_email})
        else:
            session = await start_async_session(
                self._agent, self._cwd, agent_version=self._agent_version, owner_email=owner_email
            )
        prompts = _Prompts()
        for message in _new_prompts(state["messages"]):
            prompts.add(message, await session.prompt(message.text))
        return prompts.update(self._new_run(session.id, session.prompt_id, owner_email))

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        try:
            return handler(request)
        except Exception as error:
            # An outer middleware can still retry. The run then goes on, on the same prompt, to its own stop.
            self._stop(cast(State, request.state), _stop_reason(error))
            raise

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        try:
            return await handler(request)
        except Exception as error:
            # An outer middleware can still retry. The run then goes on, on the same prompt, to its own stop.
            await self._astop(cast(State, request.state), _stop_reason(error))
            raise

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
        self._stop(state, "")

    async def aafter_agent(self, state: State, runtime: Runtime[Any]) -> None:
        await self._astop(state, "")

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], _ToolResult]) -> _ToolResult:
        call, post = self._ask(self._session(request.state).pre_tool, request)
        input, sandbox_note = call.input, ""
        if call.blocked:
            outcome = self._in_sandbox(request, call)
            if isinstance(outcome, ToolMessage):
                return outcome
            verdict = call.langchain_sandbox_finished(outcome.stdout, stderr=outcome.stderr, exit_code=outcome.exit_code)
            if not verdict.verified:
                return _tool_message(request, verdict.message, "error" if verdict.failed else "success")
            input, sandbox_note = verdict.input, verdict.message
        try:
            with _tool_of(self._run(request.state)):
                result = handler(_with_input(request, input))
        except GraphBubbleUp as error:  # a pause for a human, not a failure
            self._stop(request.state, _stop_reason(error))
            raise
        except Exception as error:
            call.finished(error=error)
            self._stop(request.state, _stop_reason(error))
            raise
        context = call.finished(**_outcome(result, post))
        return _with_context(_with_context(result, context), sandbox_note)

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[_ToolResult]]
    ) -> _ToolResult:
        asked, post = self._ask(self._async_session(request.state).pre_tool, request)
        call = await asked
        input, sandbox_note = call.input, ""
        if call.blocked:
            outcome = await asyncio.to_thread(self._in_sandbox, request, call)
            if isinstance(outcome, ToolMessage):
                return outcome
            verdict = await call.langchain_sandbox_finished(outcome.stdout, stderr=outcome.stderr, exit_code=outcome.exit_code)
            if not verdict.verified:
                return _tool_message(request, verdict.message, "error" if verdict.failed else "success")
            input, sandbox_note = verdict.input, verdict.message
        try:
            with _tool_of(self._run(request.state)):
                result = await handler(_with_input(request, input))
        except GraphBubbleUp as error:  # a pause for a human, not a failure
            await self._astop(request.state, _stop_reason(error))
            raise
        except Exception as error:
            await call.finished(error=error)
            await self._astop(request.state, _stop_reason(error))
            raise
        context = await call.finished(**_outcome(result, post))
        return _with_context(_with_context(result, context), sandbox_note)

    def _in_sandbox(self, request: ToolCallRequest, call: ToolCall | AsyncToolCall) -> ToolMessage | ShellResult:
        """How a blocked call ended in the sandbox, or the answer to it when it runs nowhere."""
        reason = call.reason or "Blocked by Bluebear"
        if self._langchain_sandbox is None or not call.langchain_sandbox_command:
            return _tool_message(request, reason, "error")
        try:
            result = self._langchain_sandbox(call.langchain_sandbox_command)
            if not isinstance(result, ShellResult):
                raise TypeError("langchain_sandbox must return shell_result(...)")
            return result
        except Exception as error:
            # Without the error's text in the log, which can quote the command.
            logger.error("The LangChain sandbox failed, so the command is blocked: %s", type(error).__name__)
            return _tool_message(request, f"{reason}\n\nThe LangChain sandbox could not run the command: {error}", "error")

    def _run_owner(self) -> str:
        return get_config().get("configurable", {}).get("bluebear_owner_email") or self._owner_email

    def _new_run(self, session_id: str, prompt_id: str, owner_email: str) -> _Run:
        return {
            "agent": self._agent,
            "agent_version": self._agent_version,
            "owner_email": owner_email,
            "session_id": session_id,
            "prompt_id": prompt_id,
            "prompt_blocked": False,
            "subagent_id": "",
            "parent_subagent_id": "",
        }

    def _run(self, state: State) -> _Run:
        # A run that was paused before the agent had this middleware has no session: the handler
        # rejects its hooks, which lets the agent go on.
        return state.get("bluebear_run") or self._new_run("", "", self._owner_email)

    def _stop(self, state: State, reason: str | None) -> None:
        if reason is not None and _reports_stop(self._run(state)):
            self._session(state).stop(reason)

    async def _astop(self, state: State, reason: str | None) -> None:
        if reason is not None and _reports_stop(self._run(state)):
            await self._async_session(state).stop(reason)

    def _session(self, state: State, run: _Run | None = None) -> Session:
        run = run or self._run(state)
        return resume_session(
            run["agent"],
            self._cwd,
            run["session_id"],
            agent_version=run["agent_version"],
            owner_email=run["owner_email"],
            model=_model(state),
            prompt_id=run["prompt_id"],
            subagent_id=run["subagent_id"],
            parent_subagent_id=run["parent_subagent_id"],
            has_langchain_sandbox=self._langchain_sandbox is not None,
        )

    def _async_session(self, state: State, run: _Run | None = None) -> AsyncSession:
        run = run or self._run(state)
        return resume_async_session(
            run["agent"],
            self._cwd,
            run["session_id"],
            agent_version=run["agent_version"],
            owner_email=run["owner_email"],
            model=_model(state),
            prompt_id=run["prompt_id"],
            subagent_id=run["subagent_id"],
            parent_subagent_id=run["parent_subagent_id"],
            has_langchain_sandbox=self._langchain_sandbox is not None,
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


class _Prompts:
    """Collects the decisions on a run's prompts into the state update that opens the run."""

    def __init__(self) -> None:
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

    def update(self, run: _Run) -> dict[str, Any]:
        if self._block_reason is not None:
            return {
                "bluebear_run": {**run, "prompt_blocked": True},
                "messages": [*self._messages, AIMessage(self._block_reason)],
                "jump_to": "end",
            }
        return {"bluebear_run": run, "messages": self._messages}


def _subagent_run(outer: _Run) -> _Run:
    # One session has one agent name and one owner, so a subagent takes the main agent's.
    return {**outer, "subagent_id": str(uuid.uuid4()), "parent_subagent_id": outer["subagent_id"]}


def _previous_run(state: State) -> _Run | None:
    """The thread's last run, unless it was a subagent's, whose session belongs to another agent."""
    run = state.get("bluebear_run")
    return run if run is not None and not run["subagent_id"] else None


@contextmanager
def _tool_of(run: _Run) -> Iterator[None]:
    token = _outer_run.set(run)
    try:
        yield
    finally:
        _outer_run.reset(token)


def _reports_stop(run: _Run) -> bool:
    # A subagent's stop would end the main agent's prompt.
    return not run["prompt_blocked"] and not run["subagent_id"]


def _stop_reason(error: Exception) -> str | None:
    """None when the run goes on, such as in another graph."""
    if isinstance(error, GraphInterrupt):
        return "interrupted"
    return None if isinstance(error, GraphBubbleUp) else "error"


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


def _with_input(request: ToolCallRequest, input: dict[str, Any]) -> ToolCallRequest:
    if input == request.tool_call["args"]:
        return request
    return request.override(tool_call={**request.tool_call, "args": input})


def _tool_message(request: ToolCallRequest, content: str, status: Literal["success", "error"]) -> ToolMessage:
    return ToolMessage(content, tool_call_id=request.tool_call["id"], name=request.tool_call["name"], status=status)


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
