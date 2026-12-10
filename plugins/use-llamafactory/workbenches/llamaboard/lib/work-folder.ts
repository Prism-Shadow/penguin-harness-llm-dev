/**
 * The work folder: the one folder on this computer that holds everything the workbench keeps —
 *
 *   <work folder>/runs/<run>/   one run each (its output_dir)
 *   <work folder>/datasets/     the user's datasets and their dataset_info.json
 *   <work folder>/drafts/       the configs the AI assists write for the launch form
 *
 * By default it is the workbench's own data folder (`host.dataPaths().dataDir`), exactly where
 * 0.2 kept these three folders, so nothing moves for a workbench that never changes it. The user
 * may choose another — a larger disk, a folder they already keep data in — from the page's
 * settings; the choice is kept in the workbench's state (`workRoot`, null for the default).
 *
 * A chosen folder is a path on the computer the workbench runs on (for an Agent on a connected
 * machine, that machine), and it must hold up:
 * - absolute, with no `.` or `..` segment (a leading `~` is the home folder);
 * - no link anywhere along it: every existing component is `lstat`ed and a link refuses the path,
 *   naming the real path to use instead. Below the home folder (or the default folder) the walk
 *   starts there, since where the system put those is not the user's choice;
 * - a directory, or nothing yet (the handler makes it, and its three folders);
 * - never the filesystem root or a system folder, and never inside one of the workbench's own
 *   runs, datasets or drafts folders;
 * - inside the home folder or the default folder — or else confirmed by the user, who is told so.
 *
 * It changes only while nothing is queued or running and no AI assist is working: a run's
 * folder, its container's mounts and an assist's draft path all name the folder they started in.
 * The folders left behind keep their runs and datasets untouched; they are listed as recent
 * folders with their run counts, and switching back shows those runs again.
 *
 * The folder in effect is checked again now and then; one that no longer holds up (removed, or a
 * link now) gives way to the default, and the page says so.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { childDirs, inside, isRealDir, RUN_NAME } from "./safe-fs.js";
import { ensureDir } from "./safe-write.js";
import type { StateStore } from "./state.js";
import type { WorkFolderCheck, WorkFolderEntry, WorkFolderProblem, WorkFolderView, WorkingAssist } from "./types.js";

/** Where a run, a dataset and a draft go, for the folder in effect. */
export interface Places {
  root: string;
  runsRoot: string;
  datasetsDir: string;
  draftsDir: string;
}

export const placesOf = (root: string): Places => ({
  root,
  runsRoot: path.join(root, "runs"),
  datasetsDir: path.join(root, "datasets"),
  draftsDir: path.join(root, "drafts"),
});

/** One instance per folder, made the first time that folder is asked for. */
export function perFolder<T>(make: (dir: string) => T): (dir: string) => T {
  const made = new Map<string, T>();
  return (dir) => {
    let got = made.get(dir);
    if (got === undefined) {
      got = make(dir);
      made.set(dir, got);
    }
    return got;
  };
}

/** The most recent folders kept. */
export const MAX_RECENT = 5;
/** How long a check of the folder in effect is trusted. */
const RECHECK_MS = 10_000;
const MAX_PATH = 1024;

/** Folders a work folder may never be, nor lie inside. */
const SYSTEM = [
  "/bin",
  "/boot",
  "/dev",
  "/etc",
  "/lib",
  "/lib32",
  "/lib64",
  "/libx32",
  "/proc",
  "/run",
  "/sbin",
  "/sys",
  "/usr",
  "/var/lib",
  "/var/run",
  "/System",
  "/Library",
  "/private/etc",
  "/private/var/db",
  "/Applications",
];

function lstatOrNull(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch {
    return null;
  }
}

/** The real path of `p`: the real path of its deepest existing ancestor, plus the rest as written. */
function realOf(p: string): string {
  const missing: string[] = [];
  let at = p;
  for (;;) {
    try {
      return path.join(fs.realpathSync(at), ...missing.reverse());
    } catch {
      const parent = path.dirname(at);
      if (parent === at) return p;
      missing.push(path.basename(at));
      at = parent;
    }
  }
}

export interface FolderRules {
  home: string;
  defaultRoot: string;
  /** The folder in effect, whose own folders a new one may not lie in. */
  current: string;
}

/** The runs under a folder's runs/ (real directories with a run's name); null when the folder is no longer there. */
export function countRuns(root: string): number | null {
  if (!isRealDir(root)) return null;
  const runs = path.join(root, "runs");
  if (!isRealDir(runs)) return 0;
  return childDirs(runs, 10_000).filter((name) => RUN_NAME.test(name)).length;
}

/** Checks a folder the user typed, before it is used. */
export function checkWorkFolder(raw: string, rules: FolderRules): WorkFolderCheck {
  let typed = raw.trim();
  if (typed === "~" || typed.startsWith("~/")) typed = path.join(rules.home, typed.slice(1));
  const problems: WorkFolderProblem[] = [];
  const result = (p: string, exists = false): WorkFolderCheck => ({
    path: p,
    problems,
    needsConfirm: false,
    exists,
    runs: exists ? (countRuns(p) ?? 0) : 0,
  });
  if (typed === "" || typed.length > MAX_PATH || typed.includes("\0") || !path.isAbsolute(typed)) {
    problems.push({ code: "not_absolute" });
    return result(typed);
  }
  const root = path.parse(typed).root;
  const segments = typed.slice(root.length).split(/[\\/]+/).filter((s) => s !== "");
  if (segments.some((s) => s === "." || s === "..")) {
    problems.push({ code: "dot_segments" });
    return result(typed);
  }
  const p = path.join(root, ...segments);

  if (p === root || SYSTEM.some((s) => p === s || inside(s, p))) problems.push({ code: "system" });
  for (const base of new Set([rules.current, rules.defaultRoot])) {
    const own = placesOf(base);
    for (const dir of [own.runsRoot, own.datasetsDir, own.draftsDir]) {
      if (p === dir || inside(dir, p)) problems.push({ code: "nested", value: dir });
    }
  }

  // Walk down from where the user's own choice begins, refusing a link at any step.
  const start = [rules.defaultRoot, rules.home].find((base) => p === base || inside(base, p)) ?? root;
  let exists = true;
  let at = start;
  const startStat = (() => {
    try {
      return fs.statSync(start);
    } catch {
      return null;
    }
  })();
  if (startStat === null) exists = false;
  else if (!startStat.isDirectory()) {
    problems.push({ code: "not_dir", value: start });
    exists = false;
  }
  if (exists) {
    for (const part of path.relative(start, p).split(path.sep).filter((s) => s !== "")) {
      at = path.join(at, part);
      const st = lstatOrNull(at);
      if (st === null) {
        exists = false;
        break;
      }
      if (st.isSymbolicLink()) {
        problems.push({ code: "link", value: realOf(p) });
        exists = false;
        break;
      }
      if (!st.isDirectory()) {
        problems.push({ code: "not_dir", value: at });
        exists = false;
        break;
      }
    }
  }
  const allowed = [rules.home, rules.defaultRoot].some((base) => inside(base, p)) || p === rules.defaultRoot;
  const out = result(p, exists && problems.length === 0);
  out.needsConfirm = !allowed && problems.length === 0;
  return out;
}

export interface WorkFolderDeps {
  store: StateStore;
  /** The workbench's own data folder: the default work folder. */
  defaultRoot: string;
  home?: string;
  now: () => number;
  log: (message: string) => void;
  /** Whether something is queued, running or being prepared by AI now. */
  busy: () => boolean;
  /** The AI assists working now, which the view names so the page can offer to stop them. */
  working?: () => WorkingAssist[];
}

export class WorkFolderBusy extends Error {}

export class WorkFolder {
  private checked: { root: string; at: number; fellBack: string | null } | null = null;
  private readonly made = new Set<string>();
  readonly home: string;

  constructor(private readonly d: WorkFolderDeps) {
    this.home = d.home ?? os.homedir();
  }

  get defaultRoot(): string {
    return this.d.defaultRoot;
  }

  private rules(current: string): FolderRules {
    return { home: this.home, defaultRoot: this.d.defaultRoot, current };
  }

  /** The folder in effect: the chosen one while it holds up, else the default. */
  private resolve(): { root: string; fellBack: string | null } {
    const chosen = this.d.store.read().workRoot;
    if (chosen === null) return { root: this.d.defaultRoot, fellBack: null };
    const now = this.d.now();
    if (this.checked !== null && this.checked.root === chosen && now - this.checked.at < RECHECK_MS) {
      return { root: this.checked.fellBack === null ? chosen : this.d.defaultRoot, fellBack: this.checked.fellBack };
    }
    const check = checkWorkFolder(chosen, this.rules(chosen));
    const holds = check.path === chosen && check.exists && check.problems.length === 0;
    if (!holds && this.checked?.fellBack !== chosen) this.d.log(`the work folder ${chosen} no longer holds up; using the default folder`);
    this.checked = { root: chosen, at: now, fellBack: holds ? null : chosen };
    return holds ? { root: chosen, fellBack: null } : { root: this.d.defaultRoot, fellBack: chosen };
  }

  /**
   * Where runs, datasets and drafts go now. The three folders are made the first time; one that
   * cannot be (a link in its place) is left as it is, and each route that needs it refuses.
   */
  places(): Places {
    const { root } = this.resolve();
    const places = placesOf(root);
    if (!this.made.has(root)) {
      let all = true;
      for (const dir of [places.runsRoot, places.datasetsDir, places.draftsDir]) {
        try {
          ensureDir(dir);
        } catch (error) {
          all = false;
          this.d.log(`could not make ${dir} (${error instanceof Error ? error.message : String(error)})`);
        }
      }
      if (all) this.made.add(root);
    }
    return places;
  }

  check(raw: string): WorkFolderCheck {
    return checkWorkFolder(raw, this.rules(this.resolve().root));
  }

  view(): WorkFolderView {
    const { root, fellBack } = this.resolve();
    const state = this.d.store.read();
    const entry = (p: string): WorkFolderEntry => ({ path: p, isDefault: p === this.d.defaultRoot, runs: countRuns(p) });
    const recent = [...state.recentRoots, this.d.defaultRoot].filter((p, i, all) => p !== root && all.indexOf(p) === i).map(entry);
    return {
      path: root,
      isDefault: root === this.d.defaultRoot,
      defaultPath: this.d.defaultRoot,
      home: this.home,
      runs: countRuns(root) ?? 0,
      recent,
      locked: this.d.busy(),
      working: this.d.working?.() ?? [],
      fellBack,
    };
  }

  /**
   * Makes `raw` the work folder (null: back to the default). Refused, with the problems, when the
   * folder does not hold up or needs a confirmation it did not get; WorkFolderBusy while
   * something is queued, running or being prepared.
   */
  async set(raw: string | null, confirm: boolean): Promise<{ problems: WorkFolderProblem[]; view: WorkFolderView | null }> {
    const target = raw === null ? null : this.check(raw);
    if (target !== null) {
      const problems = [...target.problems];
      if (problems.length === 0 && target.needsConfirm && !confirm) problems.push({ code: "confirm_needed" });
      if (problems.length > 0) return { problems, view: null };
    }
    if (this.d.busy()) throw new WorkFolderBusy();
    const next = target === null || target.path === this.d.defaultRoot ? this.d.defaultRoot : target.path;
    if (next !== this.d.defaultRoot) {
      try {
        fs.mkdirSync(next, { recursive: true });
      } catch {
        return { problems: [{ code: "unwritable", value: next }], view: null };
      }
      // Made now, it must still be the very folder checked: a real directory, reached through no link.
      const again = this.check(next);
      if (again.path !== next || !again.exists || again.problems.length > 0) return { problems: again.problems.length > 0 ? again.problems : [{ code: "unwritable", value: next }], view: null };
      try {
        const own = placesOf(next);
        for (const dir of [own.runsRoot, own.datasetsDir, own.draftsDir]) ensureDir(dir);
        fs.accessSync(next, fs.constants.W_OK);
      } catch {
        return { problems: [{ code: "unwritable", value: next }], view: null };
      }
    }
    const previous = this.resolve().root;
    await this.d.store.update((s) => {
      s.workRoot = next === this.d.defaultRoot ? null : next;
      s.recentRoots = [previous, ...s.recentRoots].filter((p, i, all) => p !== next && p !== this.d.defaultRoot && all.indexOf(p) === i).slice(0, MAX_RECENT);
    });
    this.checked = null;
    this.made.delete(next);
    return { problems: [], view: this.view() };
  }
}
