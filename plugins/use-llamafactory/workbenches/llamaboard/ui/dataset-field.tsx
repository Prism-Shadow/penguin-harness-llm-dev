/**
 * The launch form's dataset, picked from a small file tree: two folders — LlamaFactory's demo
 * data, and the user's own datasets folder — each listing its datasets as files with their row
 * count and format. The user's datasets usually arrive through the conversation above (the Agent
 * puts the file in the folder and registers it); uploading a .json / .jsonl file is the secondary
 * way in, at the foot of that folder, with its row count and three sample rows shown back.
 *
 * The rows are one radio group: arrow keys move between them, and a folder folds away.
 */
import { useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { buttonClass, FieldLegend, GlyphIcon, HiddenFileInput, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import { ApiFailure, upload } from "./api.js";
import { BUILTIN_TOKEN, DATASETS_TOKEN } from "./config-form.js";
import { tildify } from "./format.js";
import type { Strings, UploadErrorCode } from "./strings.js";
import type { DatasetInfo, DatasetPreview } from "./types.js";

export interface DatasetCatalog {
  builtin: DatasetInfo[];
  user: DatasetInfo[];
  uploadLimitBytes: number;
  /** The work folder's datasets folder. */
  datasetsDir?: string;
}

const UPLOAD_CODES: readonly UploadErrorCode[] = ["too_large", "bad_name", "not_json", "empty", "unknown_format"];

type Group = "builtin" | "user";

function FolderGroup({
  label,
  title,
  count,
  open,
  onToggle,
  children,
}: {
  label: string;
  title?: string;
  count: number;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <li className="lf-tree-group">
      <button type="button" className="lf-tree-folder" aria-expanded={open} data-tooltip={title} onClick={onToggle}>
        <GlyphIcon d={open ? ICONS.chevronDown : ICONS.chevronRight} />
        <GlyphIcon d={open ? ICONS.folderOpen : ICONS.folder} />
        <span className="lf-tree-name">{label}</span>
        <span className="lf-muted lf-num">{count}</span>
      </button>
      {open ? <ul className="lf-tree-files">{children}</ul> : null}
    </li>
  );
}

export function DatasetField({
  s,
  value,
  stage,
  catalog,
  home = null,
  onChange,
  onUploaded,
  legend = true,
}: {
  s: Strings;
  /** `<builtin>:<name>` / `<datasets>:<name>`, as the form keeps it. */
  value: string;
  /** Name the field (off inside an editor that already does). */
  legend?: boolean;
  stage: string;
  catalog: DatasetCatalog | null;
  /** The home folder, to write the datasets folder as ~/…. */
  home?: string | null;
  onChange: (value: string) => void;
  onUploaded: () => void;
}) {
  const at = value.indexOf(":");
  const dir = at > 0 ? value.slice(0, at) : "";
  const name = at > 0 ? value.slice(at + 1) : "";
  const builtin = catalog?.builtin ?? [];
  const user = catalog?.user ?? [];
  // Your own datasets start open; the demos start folded only when one of yours is picked.
  const [folded, setFolded] = useState<Record<Group, boolean>>(() => ({
    builtin: dir === DATASETS_TOKEN && user.length > 0,
    user: false,
  }));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const list = useRef<HTMLUListElement | null>(null);
  const limitMb = Math.round((catalog?.uploadLimitBytes ?? 20 * 1024 * 1024) / (1024 * 1024));

  const isPicked = (group: Group, d: DatasetInfo) => d.name === name && dir === (group === "builtin" ? BUILTIN_TOKEN : DATASETS_TOKEN);
  const current = builtin.find((d) => isPicked("builtin", d)) ?? user.find((d) => isPicked("user", d)) ?? null;
  // One row takes Tab: the one picked, else the first.
  const tabStop = current ?? builtin[0] ?? user[0] ?? null;
  const pick = (group: Group, d: DatasetInfo) => onChange(`${group === "builtin" ? BUILTIN_TOKEN : DATASETS_TOKEN}:${d.name}`);

  // Up and Down move between the visible rows, as in a file tree.
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const rows = Array.from(list.current?.querySelectorAll<HTMLButtonElement>("[role=radio]") ?? []);
    const i = rows.indexOf(e.currentTarget);
    const next = rows[e.key === "ArrowDown" ? i + 1 : i - 1];
    if (next) {
      e.preventDefault();
      next.focus();
      next.click();
    }
  };

  const send = async (file: File) => {
    setError(null);
    setPreview(null);
    if (catalog !== null && file.size > catalog.uploadLimitBytes) {
      setError(s.uploadError("too_large", limitMb));
      return;
    }
    setBusy(true);
    try {
      const got = await upload<DatasetPreview>(`/datasets?name=${encodeURIComponent(file.name)}`, await file.arrayBuffer());
      setPreview(got);
      setFolded((f) => ({ ...f, user: false }));
      onUploaded();
      onChange(`${DATASETS_TOKEN}:${got.name}`);
    } catch (e) {
      const code = e instanceof ApiFailure ? e.code.replace(/^upload_/, "") : "";
      setError((UPLOAD_CODES as readonly string[]).includes(code) ? s.uploadError(code as UploadErrorCode, limitMb) : s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setBusy(false);
    }
  };

  const row = (group: Group, d: DatasetInfo) => {
    const picked = isPicked(group, d);
    const meta = s.field.datasetRows(d.rows, d.format);
    return (
      <li key={`${group}:${d.name}`}>
        <button
          type="button"
          role="radio"
          aria-checked={picked}
          tabIndex={d === tabStop ? 0 : -1}
          className="lf-tree-file"
          data-picked={picked || undefined}
          onClick={() => pick(group, d)}
          onKeyDown={onKeyDown}
        >
          <GlyphIcon d={ICONS.file} />
          <span className="lf-tree-name">{d.name}</span>
          {d.file !== null && d.file !== `${d.name}.json` && d.file !== `${d.name}.jsonl` ? <span className="lf-muted lf-mono lf-clip">{d.file}</span> : null}
          <span className="lf-grow" />
          {d.unregistered ? (
            <span className="lf-tree-flag" data-tooltip={s.field.datasetUnregistered} aria-label={s.field.datasetUnregistered}>
              <GlyphIcon d={ICONS.info} />
            </span>
          ) : null}
          {meta !== "" ? <span className="lf-muted lf-num">{meta}</span> : null}
          {d.stages.includes(stage) ? null : <span className="lf-muted">{d.stages.map((x) => x.toUpperCase()).join("/")}</span>}
        </button>
      </li>
    );
  };

  const folder = catalog?.datasetsDir;
  return (
    <fieldset className="lf-field-wide lf-fieldset lf-stack-tight">
      {legend ? <FieldLegend>{s.field.dataset}</FieldLegend> : null}
      <ul className="lf-tree" role="radiogroup" aria-label={s.field.dataset} ref={list}>
        {builtin.length > 0 ? (
          <FolderGroup label={s.field.datasetBuiltin} count={builtin.length} open={!folded.builtin} onToggle={() => setFolded((f) => ({ ...f, builtin: !f.builtin }))}>
            {builtin.map((d) => row("builtin", d))}
          </FolderGroup>
        ) : null}
        <FolderGroup
          label={s.field.datasetMine}
          title={folder ? s.field.datasetFolder(tildify(folder, home)) : undefined}
          count={user.length}
          open={!folded.user}
          onToggle={() => setFolded((f) => ({ ...f, user: !f.user }))}
        >
          {user.map((d) => row("user", d))}
          {user.length === 0 ? <li className="lf-tree-empty lf-muted">{s.field.datasetEmpty}</li> : null}
          <li className="lf-tree-foot">
            <label className={`${buttonClass("ghost", "sm")} lf-upload`} aria-disabled={busy}>
              <HiddenFileInput
                accept=".json,.jsonl,application/json"
                disabled={busy}
                onChange={(e) => {
                  const el = e.currentTarget;
                  const file = el.files?.[0];
                  if (file) void send(file);
                  el.value = "";
                }}
              />
              {busy ? <Spinner size="sm" label={s.field.uploading} /> : <GlyphIcon d={ICONS.upload} />}
              <span>{busy ? s.field.uploading : s.field.upload}</span>
            </label>
          </li>
        </FolderGroup>
      </ul>
      {current !== null && !current.stages.includes(stage) ? <p className="lf-muted lf-note">{s.field.datasetStages(current.stages)}</p> : null}
      {error !== null ? (
        <Notice tone="danger" variant="inline">
          {error}
        </Notice>
      ) : null}
      {preview !== null ? (
        <div className="lf-preview">
          <p className="lf-muted lf-note">{s.field.uploaded(preview.name, preview.rows)}</p>
          <ol className="lf-samples">
            {preview.samples.map(([q, a], i) => (
              <li key={i}>
                <span className="lf-sample-q">{q}</span>
                {a !== "" ? <span className="lf-sample-a">{a}</span> : null}
              </li>
            ))}
          </ol>
        </div>
      ) : null}
    </fieldset>
  );
}
