"""How a tool call ended."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar


@dataclass(frozen=True)
class ShellResult:
    stdout: str
    stderr: str
    exit_code: int


@dataclass(frozen=True)
class Result:
    output: str
    error: str | None


ResultT = TypeVar("ResultT", ShellResult, Result)


def shell_result(stdout: str, *, stderr: str = "", exit_code: int) -> ShellResult:
    """The result of a `shell` action. A non-zero `exit_code` is reported as a failed command."""
    return ShellResult(stdout, stderr, exit_code)


def result(output: str = "", *, error: str | None = None) -> Result:
    """The result of any action but `shell`. An `error` is reported as a failed call, in place of the output."""
    return Result(output, error)
