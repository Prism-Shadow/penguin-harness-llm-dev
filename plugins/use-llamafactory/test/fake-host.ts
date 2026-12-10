/**
 * The one fake at the host boundary: the state document and the Session verbs an AI assist uses.
 * A Session's turn runs until the test ends it (`complete` / `fail`), which publishes the main
 * `task_end` to subscribers the way the server does; the Session reads idle a moment later.
 */
export interface FakeSession {
  id: string;
  model: { provider: string; modelId: string } | undefined;
  approvalMode: string | undefined;
  prompts: string[];
  status: "idle" | "running";
  result: { status: "running" | "completed" | "failed"; text: string; error: string | null };
  listeners: Set<(record: { payload: { type?: string }; origin?: string[] }) => void>;
}

export class FakeHost {
  state: unknown = null;
  readonly sessions = new Map<string, FakeSession>();
  readonly logs: string[] = [];
  private next = 1;

  getState(): unknown {
    return this.state;
  }

  async setState(state: unknown): Promise<void> {
    this.state = JSON.parse(JSON.stringify(state));
  }

  async createSession(opts: { model?: { provider: string; modelId: string }; approvalMode?: string } = {}): Promise<{ sessionId: string }> {
    const id = `s${this.next++}`;
    this.sessions.set(id, {
      id,
      model: opts.model,
      approvalMode: opts.approvalMode,
      prompts: [],
      status: "idle",
      result: { status: "running", text: "", error: null },
      listeners: new Set(),
    });
    return { sessionId: id };
  }

  async run(sessionId: string, input: { text: string }[]): Promise<{ sessionId: string; queued: boolean }> {
    const s = this.session(sessionId);
    s.prompts.push(input.map((i) => i.text).join("\n"));
    s.status = "running";
    s.result = { status: "running", text: "", error: null };
    return { sessionId, queued: false };
  }

  sessionStatus(sessionId: string): string {
    return this.session(sessionId).status;
  }

  async sessionResult(sessionId: string) {
    return this.session(sessionId).result;
  }

  subscribe(sessionId: string, listener: (record: { payload: { type?: string }; origin?: string[] }) => void): () => void {
    const s = this.session(sessionId);
    s.listeners.add(listener);
    return () => s.listeners.delete(listener);
  }

  log(message: string): void {
    this.logs.push(message);
  }

  /**
   * Ends every subscription to the Session, as the server does when one sits idle for its window
   * or the server restarts: nothing it publishes afterwards reaches the workbench.
   */
  dropSubscriptions(sessionId: string): void {
    this.session(sessionId).listeners.clear();
  }

  /** Ends the Session's turn with `text`: task_end first, idle right after. */
  complete(sessionId: string, text: string): void {
    this.end(sessionId, { status: "completed", text, error: null });
  }

  fail(sessionId: string, error: string): void {
    this.end(sessionId, { status: "failed", text: "", error });
  }

  private end(sessionId: string, result: FakeSession["result"]): void {
    const s = this.session(sessionId);
    for (const l of s.listeners) l({ payload: { type: "task_end" } });
    s.status = "idle";
    s.result = result;
  }

  session(id: string): FakeSession {
    const s = this.sessions.get(id);
    if (!s) throw new Error(`no session ${id}`);
    return s;
  }
}
