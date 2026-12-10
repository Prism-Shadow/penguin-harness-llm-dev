/**
 * What can be done to a run, wherever it is shown: Stop (queued or running, when the workbench
 * can stop it), Retrain (the launch page with its config under a new name — the run itself stays
 * as it was) and Delete (an ended run's folder). Stop and Delete ask first. Deleting a run ends
 * the AI tasks still working on it (a diagnosis, an RSI): the handler answers their Sessions, and
 * the page stops them.
 */
import { useState } from "react";
import { Button, ConfirmModal, GlyphIcon, ICONS, IconButton } from "@prismshadow/penguin-ui";
import { del, post, runPath } from "./api.js";
import { loadSdk } from "./sdk.js";
import type { Place } from "./place.js";
import type { Strings } from "./strings.js";
import type { RunSummary } from "./types.js";

type Pending = { kind: "stop" | "delete"; run: string } | null;

export function useRunActions(s: Strings, o: { go: (place: Place) => void; onChanged: () => void; onDeleted?: (run: string) => void }) {
  const [pending, setPending] = useState<Pending>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const confirm = async () => {
    if (pending === null) return;
    setBusy(true);
    setError(null);
    try {
      if (pending.kind === "stop") await post(runPath(pending.run, "/stop"));
      else {
        const res = await del<{ abandoned?: string[] }>(runPath(pending.run));
        const sdk = await loadSdk();
        for (const sessionId of res?.abandoned ?? []) await sdk?.abortSession(sessionId).catch(() => false);
        o.onDeleted?.(pending.run);
      }
      setPending(null);
      o.onChanged();
    } catch (e) {
      setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setBusy(false);
    }
  };

  const modal = (
    <ConfirmModal
      open={pending !== null}
      title={pending === null ? "" : pending.kind === "stop" ? s.actions.stopTitle(pending.run) : s.actions.deleteTitle(pending.run)}
      onClose={() => {
        if (!busy) setPending(null);
      }}
      onConfirm={() => void confirm()}
      confirmLabel={pending?.kind === "delete" ? s.actions.delete : s.actions.stop}
      cancelLabel={s.actions.cancel}
      tone="danger"
      glyph={pending?.kind === "delete" ? ICONS.trash : ICONS.stopCircle}
      busy={busy}
    >
      <p>{pending?.kind === "delete" ? s.actions.deleteBody : s.actions.stopBody}</p>
      {error !== null ? <p className="lf-error">{error}</p> : null}
    </ConfirmModal>
  );

  return {
    stop: (run: string) => setPending({ kind: "stop", run }),
    remove: (run: string) => setPending({ kind: "delete", run }),
    retrain: (run: string) => o.go({ view: "new", from: run }),
    modal,
  };
}

export type RunActions = ReturnType<typeof useRunActions>;

/** The actions as flat icon buttons, for a row of the task list. */
export function RowActions({ s, run, actions }: { s: Strings; run: RunSummary; actions: RunActions }) {
  return (
    <span className="lf-row-actions" onClick={(e) => e.stopPropagation()}>
      {run.canStop ? (
        <IconButton variant="ghost" size="sm" label={s.actions.stop} onClick={() => actions.stop(run.name)}>
          <GlyphIcon d={ICONS.stopCircle} />
        </IconButton>
      ) : null}
      {run.files.config ? (
        <IconButton variant="ghost" size="sm" label={s.actions.retrain} onClick={() => actions.retrain(run.name)}>
          <GlyphIcon d={ICONS.rotateCcw} />
        </IconButton>
      ) : null}
      {run.canDelete ? (
        <IconButton variant="ghost" size="sm" label={s.actions.delete} onClick={() => actions.remove(run.name)}>
          <GlyphIcon d={ICONS.trash} />
        </IconButton>
      ) : null}
    </span>
  );
}

/** The actions as labelled buttons, for a task's header. */
export function HeaderActions({ s, run, actions }: { s: Strings; run: RunSummary; actions: RunActions }) {
  return (
    <div className="lf-header-actions">
      {run.canStop ? (
        <Button size="sm" variant="secondary" onClick={() => actions.stop(run.name)} leading={<GlyphIcon d={ICONS.stopCircle} />}>
          {s.actions.stop}
        </Button>
      ) : null}
      {run.files.config ? (
        <Button size="sm" variant="secondary" onClick={() => actions.retrain(run.name)} leading={<GlyphIcon d={ICONS.rotateCcw} />}>
          {s.actions.retrain}
        </Button>
      ) : null}
      {run.canDelete ? (
        <Button size="sm" variant="danger" onClick={() => actions.remove(run.name)} leading={<GlyphIcon d={ICONS.trash} />}>
          {s.actions.delete}
        </Button>
      ) : null}
    </div>
  );
}
