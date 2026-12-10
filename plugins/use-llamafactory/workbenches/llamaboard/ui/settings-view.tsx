/**
 * The work folder dialog, behind the gear in the page's header: the folder in effect with its
 * run count, another folder to use — checked by the handler on the workbench's own computer a
 * moment after each keystroke, with a confirmation when it lies outside the home folder — and the
 * folders used before, each a click away. Nothing moves when the folder changes; the handler
 * refuses while a run is queued or running or the AI is working, and the dialog says so — naming
 * each AI task still working, with Stop, so a task nobody watches cannot hold the folder for good.
 */
import { useEffect, useState } from "react";
import { Button, Checkbox, GlyphIcon, ICONS, Input, Modal, Notice } from "@prismshadow/penguin-ui";
import { ApiFailure, post, put } from "./api.js";
import { loadSdk } from "./sdk.js";
import { tildify } from "./format.js";
import type { Strings } from "./strings.js";
import type { WorkFolderCheck, WorkFolderProblem, WorkFolderView, WorkingAssist } from "./types.js";

/** One AI task holding the folder, with Stop: an RSI stops through the handler first, so no round starts after it. */
function WorkingRow({ s, assist, onStopped }: { s: Strings; assist: WorkingAssist; onStopped: () => void }) {
  const [stopping, setStopping] = useState(false);
  const stop = async () => {
    setStopping(true);
    try {
      if (assist.kind === "rsi") await post(`/assists/${encodeURIComponent(assist.id)}/rsi/stop`).catch(() => undefined);
      const sdk = await loadSdk();
      await sdk?.abortSession(assist.sessionId).catch(() => false);
    } finally {
      setStopping(false);
      onStopped();
    }
  };
  return (
    <li className="lf-working-row">
      <span>{s.settings.working[assist.kind]}</span>
      {assist.run !== null ? <span className="lf-mono">{assist.run}</span> : null}
      <span className="lf-grow" />
      <Button size="sm" variant="ghost" loading={stopping} onClick={() => void stop()} leading={<GlyphIcon d={ICONS.stopCircle} />}>
        {s.assist.stop}
      </Button>
    </li>
  );
}

export function WorkFolderDialog({
  s,
  open,
  view,
  onClose,
  onChanged,
}: {
  s: Strings;
  open: boolean;
  /** The settings as last read; null while loading. */
  view: WorkFolderView | null;
  onClose: () => void;
  /** The folder changed (or the settings should be read again). */
  onChanged: () => void;
}) {
  const [path, setPath] = useState("");
  const [check, setCheck] = useState<WorkFolderCheck | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const home = view?.home ?? null;

  // Read the settings again each time the dialog opens.
  useEffect(() => {
    if (!open) return;
    setError(null);
    onChanged();
  }, [open]);

  // The handler's check of the folder typed, a moment after each change.
  useEffect(() => {
    if (!open || path.trim() === "") {
      setCheck(null);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      post<WorkFolderCheck>("/settings/check", { path }).then(
        (c) => live && setCheck(c),
        () => live && setCheck(null),
      );
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [path, open]);
  useEffect(() => setConfirmed(false), [check?.path]);

  const apply = async (target: string | null, confirm: boolean) => {
    setBusy(true);
    setError(null);
    try {
      await put<{ settings: WorkFolderView }>("/settings", { path: target, confirm });
      setPath("");
      setCheck(null);
      onChanged();
    } catch (e) {
      // A refused folder answers the work folder's problems, not a config's.
      if (e instanceof ApiFailure && e.problems.length > 0) setError((e.problems as unknown as WorkFolderProblem[]).map((p) => s.settings.problem(p)).join(" "));
      else setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setBusy(false);
    }
  };

  const locked = view?.locked ?? false;
  const usable = check !== null && check.problems.length === 0 && check.path !== view?.path && (!check.needsConfirm || confirmed);
  const checkLine =
    check === null || check.problems.length > 0 ? null : check.path === view?.path ? null : check.exists ? s.settings.exists(check.runs) : s.settings.missing;

  return (
    <Modal
      open={open}
      title={s.settings.title}
      onClose={onClose}
      widthClass="lf-folder-dialog"
      footer={
        <div className="lf-dialog-foot">
          <Button variant="ghost" onClick={onClose}>
            {s.actions.cancel}
          </Button>
          <Button variant="primary" disabled={!usable || locked} loading={busy} onClick={() => void apply(check!.path, check!.needsConfirm)}>
            {s.settings.apply}
          </Button>
        </div>
      }
    >
      <div className="lf-stack">
        <p className="lf-muted lf-note">{s.settings.intro}</p>
        {view !== null ? (
          <div className="lf-folder-row" data-current>
            <GlyphIcon d={ICONS.folderOpen} />
            <span className="lf-mono lf-folder-path" title={view.path}>
              {tildify(view.path, home)}
            </span>
            {view.isDefault ? <span className="lf-badge">{s.settings.isDefault}</span> : null}
            <span className="lf-grow" />
            <span className="lf-muted lf-num">{s.settings.runs(view.runs)}</span>
          </div>
        ) : null}
        {view?.fellBack ? (
          <Notice tone="attention" variant="inline">
            {s.settings.fellBack(tildify(view.fellBack, home))}
          </Notice>
        ) : null}
        {locked ? (
          <Notice tone="info" variant="inline">
            {s.settings.locked}
          </Notice>
        ) : null}
        {view !== null && view.working.length > 0 ? (
          <ul className="lf-working" aria-label={s.settings.workingTitle}>
            {view.working.map((a) => (
              <WorkingRow key={a.id} s={s} assist={a} onStopped={onChanged} />
            ))}
          </ul>
        ) : null}

        <div className="lf-stack-tight">
          <Input
            label={s.settings.newPath}
            value={path}
            placeholder={s.settings.placeholder}
            spellCheck={false}
            autoComplete="off"
            disabled={locked}
            onChange={(e) => setPath(e.target.value)}
            error={check !== null && check.problems.length > 0 ? check.problems.map((p) => s.settings.problem(p)).join(" ") : undefined}
            hint={checkLine ?? undefined}
          />
          {check !== null && check.problems.length === 0 && check.needsConfirm ? <Checkbox checked={confirmed} onChange={setConfirmed} label={s.settings.confirm} /> : null}
        </div>

        {view !== null && view.recent.length > 0 ? (
          <div className="lf-stack-tight">
            <h3 className="lf-h3">{s.settings.recent}</h3>
            <ul className="lf-folder-list">
              {view.recent.map((r) => (
                <li key={r.path} className="lf-folder-row">
                  <GlyphIcon d={ICONS.folder} />
                  <span className="lf-mono lf-folder-path" title={r.path}>
                    {tildify(r.path, home)}
                  </span>
                  {r.isDefault ? <span className="lf-badge">{s.settings.isDefault}</span> : null}
                  <span className="lf-grow" />
                  <span className="lf-muted lf-num">{r.runs === null ? s.settings.gone : s.settings.runs(r.runs)}</span>
                  <Button size="sm" variant="secondary" disabled={locked || busy || (r.runs === null && !r.isDefault)} onClick={() => void apply(r.isDefault ? null : r.path, true)}>
                    {s.settings.use}
                  </Button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <p className="lf-muted lf-note">{s.settings.keepNote}</p>
        {error !== null ? (
          <Notice tone="danger" variant="inline">
            {error}
          </Notice>
        ) : null}
      </div>
    </Modal>
  );
}
