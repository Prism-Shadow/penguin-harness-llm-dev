/**
 * The Web App address of a run's task page, for the started message and for the Agent to hand the
 * user in a chat: `/app/<project>/<agent>/<workbench>/main?at=%2Ftasks%2F<run>` — the app route of
 * this workbench's tab, with the place inside it (ui/place.ts) as `at`.
 *
 * The Project, Agent and workbench ids come from the Agent-level data folder the host gives the
 * workbench, `<root>/projects/<project>/agents/<agent>/app/data/<workbench>`. A folder of any
 * other shape gives no link (null) rather than a wrong one.
 */

/** The address of `run`'s task page, or null when `dataDir` is not an Agent-level data folder. */
export function taskLink(dataDir: string, run: string): string | null {
  const parts = dataDir.split(/[\\/]+/).filter((p) => p !== "");
  if (parts.length < 7) return null;
  const [projects, project, agents, agent, app, data, workbench] = parts.slice(-7) as [string, string, string, string, string, string, string];
  if (projects !== "projects" || agents !== "agents" || app !== "app" || data !== "data") return null;
  if ([project, agent, workbench].some((id) => id === "." || id === "..")) return null;
  const at = `/tasks/${encodeURIComponent(run)}`;
  return `/app/${encodeURIComponent(project)}/${encodeURIComponent(agent)}/${encodeURIComponent(workbench)}/main?at=${encodeURIComponent(at)}`;
}
