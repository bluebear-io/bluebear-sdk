"""Runs a LangChain agent with the middleware, through a stand-in for the handler's binary."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.tools import StructuredTool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

import bluebear_langchain as bluebear
from bluebear_sdk._transport import BINARY

HANDLER = """#!{python}
import json, pathlib, sys
home = pathlib.Path(__file__).parent
hook = json.load(sys.stdin)
with open(home / "hooks", "a") as hooks:
    hooks.write(json.dumps({{**hook["event"], "owner_email": hook.get("owner_email", "")}}) + "\\n")
event, response = hook["event"], {{}}
command = event.get("tool", {{}}).get("shell", {{}}).get("command", "")
if sys.argv[3] == "Prompt" and "secret" in event["prompt"]:
    response = {{"block": True, "reason": "no secrets"}}
if sys.argv[3] == "PreToolCall" and command.startswith("rm"):
    response = {{"block": True, "reason": "no deletes"}}
if sys.argv[3] == "PreToolCall" and command == "ls":
    response = {{"updated_input": json.dumps({{"command": "ls # checked"}})}}
if sys.argv[3] == "PreToolCall" and ("npm" in command or "curl" in json.dumps(event["tool"])):
    response = {{"block": True, "reason": "not here"}}
    if command and hook.get("has_langchain_sandbox"):
        response["langchain_sandbox_command"] = "wrapped " + command
if sys.argv[3] == "LangchainSandboxResult" and "unanswered" not in command:
    result = hook["langchain_sandbox_result"]
    seen = f"exit={{result.get('exit_code', 0)}} {{result['stdout']}}"
    if "curl" in command and not result.get("exit_code"):
        updated = json.dumps({{"command": command + " # checked"}})
        response = {{"langchain_sandbox_verified": True, "additional_context": seen, "updated_input": updated}}
    else:
        response = {{"block": bool(result.get("exit_code")), "reason": seen}}
print(json.dumps(response))
"""


class Model(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


@tool
def run(command: str) -> str:
    """Run a command."""
    return f"ran {command}"


@tool
def lookup(topic: str) -> str:
    """Look a topic up."""
    raise ValueError("lookup is down")


RUN = bluebear.Tool(
    pre=lambda args: bluebear.shell(args["command"]),
    post=lambda message: bluebear.shell_result(message.text, exit_code=3 if "false" in message.text else 0),
)


class Harness:
    def __init__(self, home: Path, use_async: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        self._home = home
        self._use_async = use_async
        binary = home / BINARY
        binary.write_text(HANDLER.format(python=sys.executable))
        binary.chmod(0o755)
        monkeypatch.setenv("PATH", str(home))
        self.middleware = bluebear.Middleware(
            "acme",
            tools={"run": RUN},
            cwd="/work",
            owner_email="default@acme.com",
            langchain_sandbox=self._sandbox,
        )
        self.checkpointer = InMemorySaver()

    def _sandbox(self, command: str) -> bluebear.ShellResult:
        if "broken" in command:
            raise RuntimeError("no sandbox")
        return bluebear.shell_result(f"sandboxed {command}", exit_code=4 if "fails" in command else 0)

    def agent(self, answers: Iterator[AIMessage], tools: list[Any], **options: Any) -> Any:
        return create_agent(Model(messages=answers), tools=tools, middleware=[self.middleware], **options)

    def invoke(self, agent: Any, input: Any, **configurable: Any) -> list[Any]:
        config = {"configurable": {"thread_id": "t1", **configurable}}
        result = asyncio.run(agent.ainvoke(input, config)) if self._use_async else agent.invoke(input, config)
        return list(result["messages"])

    def ask(self, prompts: list[str], answers: list[AIMessage], **configurable: Any) -> list[Any]:
        agent = self.agent(iter(answers), [run, lookup], checkpointer=self.checkpointer)
        return self.invoke(agent, {"messages": [HumanMessage(prompt) for prompt in prompts]}, **configurable)

    def hooks(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (self._home / "hooks").read_text().splitlines()]


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def harness(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, request.param, monkeypatch)


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_a_run_is_reported_and_the_command_bluebear_returned_is_run(harness: Harness) -> None:
    messages = harness.ask(["list files"], [_call("run", {"command": "ls"}), AIMessage("done")])

    assert [message.text for message in messages if isinstance(message, ToolMessage)] == ["ran ls # checked"]
    hooks = harness.hooks()
    assert [hook["event_type"].removeprefix("EVENT_TYPE_") for hook in hooks] == [
        "SESSION_START",
        "PROMPT",
        "LLM_RESPONSE",
        "PRE_TOOL_CALL",
        "POST_TOOL_CALL",
        "LLM_RESPONSE",
        "STOP",
    ]
    assert json.loads(hooks[2]["llm_tool_uses"][0]["input"]) == {"command": "ls"}
    assert hooks[3]["tool"]["call_id"] == "c1"
    assert hooks[3]["tool"]["raw"]["name"] == "run"


def test_a_blocked_tool_does_not_run_and_the_model_reads_why(harness: Harness) -> None:
    messages = harness.ask(["clean up"], [_call("run", {"command": "rm -rf x"}), AIMessage("ok")])

    (result,) = [message for message in messages if isinstance(message, ToolMessage)]
    assert (result.text, result.status) == ("no deletes", "error")


def test_a_blocked_prompt_never_reaches_the_model_and_the_thread_goes_on(harness: Harness) -> None:
    messages = harness.ask(["my secret", "another secret"], [])

    assert [message.text for message in messages] == ["[Prompt blocked by Bluebear]", "[Prompt blocked by Bluebear]", "no secrets"]

    messages = harness.ask(["hello"], [AIMessage("hi")])

    assert messages[-1].text == "hi"
    assert not any("secret" in message.text for message in messages if isinstance(message, HumanMessage))
    hooks = harness.hooks()
    assert len({hook["session_id"] for hook in hooks}) == 1
    assert [hook["event_type"] for hook in hooks].count("EVENT_TYPE_SESSION_START") == 1


def test_a_tool_that_raises_is_reported_as_failed(harness: Harness) -> None:
    with pytest.raises(ValueError, match="lookup is down"):
        harness.ask(["look it up"], [_call("lookup", {"topic": "x"})])

    post, stop = harness.hooks()[-2:]
    assert post["event_type"] == "EVENT_TYPE_POST_TOOL_CALL_FAILURE"
    assert post["tool"]["category"] == "TOOL_CATEGORY_OTHER"
    assert (stop["event_type"], stop["stop_reason"]) == ("EVENT_TYPE_STOP", "error")


def test_a_model_that_fails_ends_the_turn(harness: Harness) -> None:
    def down() -> Iterator[AIMessage]:
        raise ConnectionError("model is down")
        yield

    with pytest.raises(ConnectionError, match="model is down"):
        harness.invoke(harness.agent(down(), [run]), {"messages": [HumanMessage("hello")]})

    stop = harness.hooks()[-1]
    assert (stop["event_type"], stop["stop_reason"]) == ("EVENT_TYPE_STOP", "error")


def test_a_pause_for_a_human_is_reported_and_the_resumed_run_stays_on_the_prompt(harness: Harness) -> None:
    @tool
    def approve(what: str) -> str:
        """Ask a human."""
        return str(interrupt(what))

    answers = iter([_call("approve", {"what": "deploy"}), AIMessage("deployed")])
    agent = harness.agent(answers, [approve], checkpointer=harness.checkpointer)
    harness.invoke(agent, {"messages": [HumanMessage("deploy")]}, bluebear_owner_email="dana@acme.com")
    paused = harness.hooks()
    assert (paused[-1]["event_type"], paused[-1]["stop_reason"]) == ("EVENT_TYPE_STOP", "interrupted")

    messages = harness.invoke(agent, Command(resume="yes"))

    assert messages[-1].text == "deployed"
    hooks = harness.hooks()
    assert hooks[-1]["event_type"] == "EVENT_TYPE_STOP" and "stop_reason" not in hooks[-1]
    assert len({hook["prompt_id"] for hook in hooks[1:]}) == 1
    assert {hook["owner_email"] for hook in hooks} == {"dana@acme.com"}


def test_each_run_can_have_its_own_owner(harness: Harness) -> None:
    harness.ask(["one"], [AIMessage("1")], bluebear_owner_email="dana@acme.com")
    harness.ask(["two"], [AIMessage("2")])

    owners = {hook["prompt"]: hook["owner_email"] for hook in harness.hooks() if "prompt" in hook}
    assert owners == {"one": "dana@acme.com", "two": "default@acme.com"}


def test_an_agent_that_a_tool_runs_is_a_subagent_in_the_same_session(harness: Harness) -> None:
    def delegating(name: str, inner: Any) -> Any:
        def delegate() -> str:
            return str(inner.invoke({"messages": [HumanMessage("subtask")]})["messages"][-1].text)

        async def adelegate() -> str:
            return str((await inner.ainvoke({"messages": [HumanMessage("subtask")]}))["messages"][-1].text)

        return StructuredTool.from_function(delegate, adelegate, name=name, description="Run another agent.")

    leaf = harness.agent(iter([_call("run", {"command": "pwd"}, "leaf"), AIMessage("leaf done")]), [run])
    middle = harness.agent(iter([_call("ask_leaf", {}, "middle"), AIMessage("middle done")]), [delegating("ask_leaf", leaf)])
    main = harness.agent(iter([_call("ask_middle", {}, "main"), AIMessage("done")]), [delegating("ask_middle", middle)])

    messages = harness.invoke(main, {"messages": [HumanMessage("go")]}, bluebear_owner_email="dana@acme.com")

    assert messages[-1].text == "done"
    hooks = harness.hooks()
    types = [hook["event_type"].removeprefix("EVENT_TYPE_") for hook in hooks]
    assert (types.count("SESSION_START"), types.count("PROMPT"), types.count("STOP")) == (1, 1, 1)
    assert len({(hook["session_id"], hook["owner_email"]) for hook in hooks}) == 1
    assert len({hook["prompt_id"] for hook in hooks[1:]}) == 1
    calls = {hook["tool"]["call_id"]: hook for hook in hooks if hook["event_type"] == "EVENT_TYPE_PRE_TOOL_CALL"}
    assert "subagent_id" not in calls["main"]
    assert calls["middle"]["subagent_id"] and "parent_subagent_id" not in calls["middle"]
    assert calls["leaf"]["parent_subagent_id"] == calls["middle"]["subagent_id"] != calls["leaf"]["subagent_id"]


def test_a_command_that_post_says_failed_is_reported_as_failed(harness: Harness) -> None:
    harness.ask(["run it"], [_call("run", {"command": "false"}), AIMessage("it failed")])

    (post,) = [hook for hook in harness.hooks() if hook["event_type"].startswith("EVENT_TYPE_POST_TOOL_CALL")]
    assert post["event_type"] == "EVENT_TYPE_POST_TOOL_CALL_FAILURE"
    assert post["tool"]["shell"]["exit_code"] == 3


@pytest.mark.parametrize(
    "tool",
    [
        bluebear.Tool(pre=lambda args: bluebear.read_file(args["missing"]), post=lambda message: bluebear.result(message.text)),
        bluebear.Tool(pre=lambda args: bluebear.read_file("a"), post=lambda message: bluebear.result(message.artifact["missing"])),
    ],
    ids=["pre", "post"],
)
def test_a_pre_or_post_that_fails_does_not_break_the_agent(harness: Harness, tool: bluebear.Tool) -> None:
    harness.middleware = bluebear.Middleware("acme", tools={"run": tool})

    messages = harness.ask(["list files"], [_call("run", {"command": "ls"}), AIMessage("done")])

    assert [message.text for message in messages if isinstance(message, ToolMessage)] == ["ran ls"]


def test_a_missing_handler_does_not_break_the_agent(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")

    messages = harness.ask(["list files"], [_call("run", {"command": "ls"}), AIMessage("done")])

    assert [message.text for message in messages] == ["list files", "", "ran ls", "done"]


@pytest.mark.parametrize(
    ("command", "status", "ran_here", "expected"),
    [
        ("npm install x", "success", False, "exit=0 sandboxed wrapped npm install x"),
        ("npm fails", "error", False, "exit=4 sandboxed wrapped npm fails"),
        ("curl x", "success", True, "exit=0 sandboxed wrapped curl x"),
        ("curl fails", "error", False, "exit=4 sandboxed wrapped curl fails"),
        ("npm broken", "error", False, "no sandbox"),
        ("curl broken", "error", False, "no sandbox"),
        ("npm unanswered", "error", False, "could not check"),
        ("curl unanswered", "error", False, "could not check"),
        ("rm x", "error", False, "no deletes"),
    ],
)
def test_policy_decides_where_a_command_runs(
    harness: Harness, command: str, status: str, ran_here: bool, expected: str
) -> None:
    messages = harness.ask(["go"], [_call("run", {"command": command}), AIMessage("done")])

    [message] = [message for message in messages if isinstance(message, ToolMessage)]
    assert message.status == status
    assert expected in message.text
    assert (f"ran {command} # checked" in message.text) == ran_here
    assert any("POST_TOOL_CALL" in hook["event_type"] for hook in harness.hooks()) == ran_here


def test_without_a_sandbox_a_command_for_it_is_blocked(harness: Harness) -> None:
    harness.middleware = bluebear.Middleware("acme", tools={"run": RUN})

    messages = harness.ask(["go"], [_call("run", {"command": "npm install x"}), AIMessage("done")])

    [message] = [message for message in messages if isinstance(message, ToolMessage)]
    assert (message.status, message.text) == ("error", "not here")


def test_a_call_that_is_not_a_shell_command_is_never_sent_to_the_sandbox(harness: Harness) -> None:
    messages = harness.ask(["go"], [_call("lookup", {"topic": "curl"}), AIMessage("done")])

    [message] = [message for message in messages if isinstance(message, ToolMessage)]
    assert (message.status, message.text) == ("error", "not here")
