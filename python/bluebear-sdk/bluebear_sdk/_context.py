from __future__ import annotations

import os
from dataclasses import dataclass

from .generated.types import Event, EventType, NativeHook


@dataclass
class SessionContext:
    """What every hook of a session repeats."""

    agent: str
    agent_version: str
    owner_email: str
    session_id: str
    cwd: str
    model: str
    prompt_id: str = ""
    subagent_id: str = ""
    parent_subagent_id: str = ""
    has_langchain_sandbox: bool = False

    def hook(self, event_type: EventType, fields: Event | None = None) -> NativeHook:
        event: Event = {
            "event_type": event_type,
            "agent": self.agent,
            "agent_version": self.agent_version,
            "session_id": self.session_id,
            "prompt_id": self.prompt_id,
            "subagent_id": self.subagent_id,
            "parent_subagent_id": self.parent_subagent_id,
            "working_directory": self.cwd,
            "workspace_root": self.cwd,
            "model": self.model,
        }
        event.update(fields or {})
        return {"event": event, "owner_email": self.owner_email, "has_langchain_sandbox": self.has_langchain_sandbox}

    def path(self, path: str | os.PathLike[str]) -> str:
        return os.path.normpath(os.path.join(self.cwd, path))
