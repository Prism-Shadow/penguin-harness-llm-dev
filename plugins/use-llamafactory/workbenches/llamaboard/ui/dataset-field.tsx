/**
 * The launch form's dataset: where it comes from (LlamaFactory's demos, or the user's own
 * datasets folder), which one, and an upload of a .json / .jsonl file that the handler detects,
 * counts and registers — with its row count and three sample rows shown back.
 */
import { useState } from "react";
import { buttonClass, FieldLegend, GlyphIcon, HiddenFileInput, ICONS, Notice, Segmented, Select, Spinner } from "@prismshadow/penguin-ui";
import { ApiFailure, upload } from "./api.js";
import { BUILTIN_TOKEN, DATASETS_TOKEN } from "./config-form.js";
import type { Strings, UploadErrorCode } from "./strings.js";
import type { DatasetInfo, DatasetPreview } from "./types.js";

export interface DatasetCatalog {
  builtin: DatasetInfo[];
  user: DatasetInfo[];
  uploadLimitBytes: number;
}

const UPLOAD_CODES: readonly UploadErrorCode[] = ["too_large", "bad_name", "not_json", "empty", "unknown_format"];

export function DatasetField({
  s,
  value,
  stage,
  catalog,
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
  onChange: (value: string) => void;
  onUploaded: () => void;
}) {
  const at = value.indexOf(":");
  const dir = at > 0 ? value.slice(0, at) : "";
  const name = at > 0 ? value.slice(at + 1) : "";
  const builtinOffered = (catalog?.builtin.length ?? 0) > 0;
  // The source follows the dataset picked until the user switches it.
  const [picked, setSource] = useState<"builtin" | "user" | null>(null);
  const source = picked ?? (dir === BUILTIN_TOKEN && builtinOffered ? "builtin" : dir === DATASETS_TOKEN || !builtinOffered ? "user" : "builtin");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);

  const list = source === "builtin" ? (catalog?.builtin ?? []) : (catalog?.user ?? []);
  const token = source === "builtin" ? BUILTIN_TOKEN : DATASETS_TOKEN;
  const current = list.find((d) => d.name === name && dir === token) ?? null;
  const limitMb = Math.round((catalog?.uploadLimitBytes ?? 20 * 1024 * 1024) / (1024 * 1024));

  const pick = async (file: File) => {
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
      setSource("user");
      onUploaded();
      onChange(`${DATASETS_TOKEN}:${got.name}`);
    } catch (e) {
      const code = e instanceof ApiFailure ? e.code.replace(/^upload_/, "") : "";
      setError((UPLOAD_CODES as readonly string[]).includes(code) ? s.uploadError(code as UploadErrorCode, limitMb) : s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <fieldset className="lf-field-wide lf-fieldset lf-stack-tight">
      {legend ? <FieldLegend>{s.field.dataset}</FieldLegend> : null}
      {builtinOffered ? (
        <Segmented
          cols={2}
          value={source}
          onChange={(v) => setSource(v)}
          options={[
            { value: "builtin", label: s.field.datasetBuiltin },
            { value: "user", label: s.field.datasetMine },
          ]}
        />
      ) : null}
      <div className="lf-dataset-row">
        <div className="lf-grow">
          <Select aria-label={s.field.dataset} value={current ? current.name : ""} onChange={(e) => onChange(e.target.value === "" ? "" : `${token}:${e.target.value}`)}>
            <option value="">{s.field.datasetPick}</option>
            {list.map((d) => (
              <option key={d.name} value={d.name}>
                {d.name}
              </option>
            ))}
          </Select>
        </div>
        <label className={`${buttonClass("secondary", "md")} lf-upload`} aria-disabled={busy}>
          <HiddenFileInput
            accept=".json,.jsonl,application/json"
            disabled={busy}
            onChange={(e) => {
              const el = e.currentTarget;
              const file = el.files?.[0];
              if (file) void pick(file);
              el.value = "";
            }}
          />
          {busy ? <Spinner size="sm" label={s.field.uploading} /> : <GlyphIcon d={ICONS.upload} />}
          <span>{busy ? s.field.uploading : s.field.upload}</span>
        </label>
      </div>
      {current ? (
        <p className="lf-muted lf-note">
          {s.field.datasetRows(current.rows, current.format)}
          {current.stages.includes(stage) ? "" : ` · ${s.field.datasetStages(current.stages)}`}
        </p>
      ) : null}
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
