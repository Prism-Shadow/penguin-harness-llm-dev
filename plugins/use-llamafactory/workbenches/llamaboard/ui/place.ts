/**
 * Where the user is inside the app, kept in the host's address (`penguin:location`) so a reload,
 * a link, Back and Forward come back to it:
 *
 *   /new                      the launch page (`?from=<run>`: Retrain that run)
 *   /tasks                    the task list (`?sel=<run>`: that row picked out)
 *   /tasks/<run>[/<tab>]      one task: curves, config, results or log; with no tab, its curves once
 *                             it has points, else its log
 *                             (`?compare=a,b`: runs overlaid on the curves; `?smooth=0.6`)
 *
 * No place at all is the home: the task list when there are runs, the launch page when there
 * are none. The 0.1 places (`/runs`, `/curves?run=x`, …) still lead where they used to.
 */

export type DetailTab = "curves" | "config" | "results" | "log";
export const DETAIL_TABS: readonly DetailTab[] = ["curves", "config", "results", "log"];
export const DEFAULT_SMOOTHING = 0.6;

export type Place =
  | { view: "home" }
  | { view: "new"; from: string | null }
  | { view: "tasks"; sel: string | null }
  | { view: "task"; run: string; tab: DetailTab | null; compare: string[]; smoothing: number };

/** A run's task, on the tab it opens with. */
export const taskPlace = (run: string): Place => ({ view: "task", run, tab: null, compare: [], smoothing: DEFAULT_SMOOTHING });

const smoothingOf = (params: URLSearchParams) => {
  const v = Number(params.get("smooth"));
  return params.has("smooth") && Number.isFinite(v) ? Math.min(Math.max(v, 0), 0.99) : DEFAULT_SMOOTHING;
};
const compareOf = (params: URLSearchParams) => (params.get("compare") ?? "").split(",").filter((n) => n !== "");

export function parsePlace(at: string): Place {
  const raw = at.replace(/^#/, "");
  if (raw === "" || raw === "/") return { view: "home" };
  const [pathPart = "", query = ""] = raw.split("?");
  const params = new URLSearchParams(query);
  const parts = pathPart.split("/").filter((p) => p !== "");
  const dec = (s: string) => {
    try {
      return decodeURIComponent(s);
    } catch {
      return s;
    }
  };
  const [head, run, tab] = parts.map(dec);
  if (head === "new") return { view: "new", from: params.get("from") || null };
  if (head === "tasks" && run === undefined) return { view: "tasks", sel: params.get("sel") || null };
  if (head === "tasks" && run !== undefined) {
    return {
      view: "task",
      run,
      tab: (DETAIL_TABS as readonly string[]).includes(tab ?? "") ? (tab as DetailTab) : null,
      compare: compareOf(params),
      smoothing: smoothingOf(params),
    };
  }
  // 0.1: /runs, and /<tab>?run=<run>
  if (head === "runs") return { view: "tasks", sel: null };
  const old = params.get("run");
  if (old && (DETAIL_TABS as readonly string[]).includes(head ?? "")) {
    return { view: "task", run: old, tab: head as DetailTab, compare: compareOf(params), smoothing: smoothingOf(params) };
  }
  return { view: "home" };
}

export function placeOf(p: Place): string {
  const q = (params: URLSearchParams) => {
    const s = params.toString();
    return s === "" ? "" : `?${s}`;
  };
  switch (p.view) {
    case "home":
      return "";
    case "new": {
      const params = new URLSearchParams();
      if (p.from) params.set("from", p.from);
      return `/new${q(params)}`;
    }
    case "tasks": {
      const params = new URLSearchParams();
      if (p.sel) params.set("sel", p.sel);
      return `/tasks${q(params)}`;
    }
    case "task": {
      const params = new URLSearchParams();
      if (p.tab !== "config" && p.tab !== "results" && p.tab !== "log" && p.compare.length > 0 && !(p.compare.length === 1 && p.compare[0] === p.run))
        params.set("compare", p.compare.join(","));
      if (p.smoothing !== DEFAULT_SMOOTHING) params.set("smooth", String(p.smoothing));
      return `/tasks/${encodeURIComponent(p.run)}${p.tab === null ? "" : `/${p.tab}`}${q(params)}`;
    }
  }
}
