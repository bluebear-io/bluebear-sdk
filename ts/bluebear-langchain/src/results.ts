/** How a tool call ended. */

export interface ShellResult {
  readonly kind: "shell";
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
}

export interface Result {
  readonly kind: "other";
  readonly output: string;
  readonly error: string | undefined;
}

/** The result of a `shell` action. A non-zero `exitCode` is reported as a failed command. */
export function shellResult(stdout: string, options: { exitCode: number; stderr?: string }): ShellResult {
  return { kind: "shell", stdout, stderr: options.stderr ?? "", exitCode: options.exitCode };
}

/** The result of any action but `shell`. An `error` is reported as a failed call, in place of the output. */
export function result(output: string, options: { error?: string } = {}): Result {
  return { kind: "other", output, error: options.error };
}
