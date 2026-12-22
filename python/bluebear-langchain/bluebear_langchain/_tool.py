from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import ToolMessage

from ._actions import Action
from ._results import Result, ResultT, ShellResult


class Tool:
    """Describes a tool to Bluebear, before and after each call.

    `pre` gets the arguments the model sent and returns what the call will do. `post` gets the
    message the tool returned, with its `artifact`, and returns how the call ended, in the result
    type of `pre`'s action.

        bluebear.Tool(
            pre=lambda args: bluebear.shell(args["command"]),
            post=lambda message: bluebear.shell_result(message.text, exit_code=message.artifact),
        )

    `post` does not run when the tool raised, which is reported as a failure with the error's text,
    when the call was blocked, or when the tool returned a LangGraph `Command`, which has no output.
    """

    # ResultT belongs to the constructor and not to the class: a dict of tools would otherwise need
    # Tool[Any], from which a type checker infers Any for each tool and accepts any `post`.
    def __init__(
        self, *, pre: Callable[[dict[str, Any]], Action[ResultT]], post: Callable[[ToolMessage], ResultT]
    ) -> None:
        self.pre: Callable[[dict[str, Any]], Action[Any]] = pre
        self.post: Callable[[ToolMessage], ShellResult | Result] = post
