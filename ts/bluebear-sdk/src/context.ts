import path from "node:path";

import type { Event, EventType, NativeHook } from "./generated/types.js";

/** What every hook of a session repeats. */
export class SessionContext {
  constructor(
    readonly agent: string,
    readonly agentVersion: string,
    readonly ownerEmail: string,
    readonly sessionId: string,
    readonly cwd: string,
    readonly model: string,
    public promptId = "",
    readonly subagentId = "",
    readonly parentSubagentId = "",
    readonly hasLangchainSandbox = false,
  ) {}

  hook(eventType: EventType, fields: Event = {}): NativeHook {
    return {
      event: {
        event_type: eventType,
        agent: this.agent,
        agent_version: this.agentVersion,
        session_id: this.sessionId,
        prompt_id: this.promptId,
        subagent_id: this.subagentId,
        parent_subagent_id: this.parentSubagentId,
        working_directory: this.cwd,
        workspace_root: this.cwd,
        model: this.model,
        ...fields,
      },
      owner_email: this.ownerEmail,
      has_langchain_sandbox: this.hasLangchainSandbox,
    };
  }

  path(relative: string): string {
    return path.resolve(this.cwd, relative);
  }
}
