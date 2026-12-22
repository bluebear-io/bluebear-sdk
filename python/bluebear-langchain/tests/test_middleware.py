"""Runs a LangChain agent with the middleware, through a stand-in for the handler's binary."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import bluebear_langchain as bluebear
from bluebear_sdk._transport import BINARY

HANDLER = """#!{python}
import json, pathlib, sys
home = pathlib.Path(__file__).parent
hook = json.load(sys.stdin)
with open(home / "hooks", "a") as hooks:
    hooks.write(json.dumps(hook["event"]) + "\\n")
event, response = hook["event"], {{}}
command = event.get("tool", {{}}).get("shell", {{}}).get("command", "")
if sys.argv[3] == "Prompt" and "secret" in event["prompt"]:
    response = {{"block": True, "reason": "no secrets"}}
if sys.argv[3] == "PreToolCall" and command.startswith("rm"):
    response = {{"block": True, "reason": "no deletes"}}
if sys.argv[3] == "PreToolCall" and command == "ls":
    response = {{"updated_input": json.dumps({{"command": "ls # checked"}})}}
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
            tools={
                "run": bluebear.Tool(
                    pre=lambda args: bluebear.shell(args["command"]),
                    post=lambda message: bluebear.shell_result(message.text, exit_code=3 if "false" in message.text else 0),
                )
            },
            cwd="/work",
        )
        self.checkpointer = InMemorySaver()

    def ask(self, prompts: list[str], answers: list[AIMessage]) -> list[Any]:
        agent: Any = create_agent(
            Model(messages=iter(answers)), tools=[run, lookup], middleware=[self.middleware], checkpointer=self.checkpointer
        )
        state = {"messages": [HumanMessage(prompt) for prompt in prompts]}
        config = {"configurable": {"thread_id": "t1"}}
        result = asyncio.run(agent.ainvoke(state, config)) if self._use_async else agent.invoke(state, config)
        return list(result["messages"])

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

    last = harness.hooks()[-1]
    assert last["event_type"] == "EVENT_TYPE_POST_TOOL_CALL_FAILURE"
    assert last["tool"]["category"] == "TOOL_CATEGORY_OTHER"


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
