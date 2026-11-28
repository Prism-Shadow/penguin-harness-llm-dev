/**
 * The settings form: every path, image, GPU, port and budget the jobs use, grouped, each field
 * showing its default as the placeholder. Saved on Save; Cancel leaves the saved ones as they were.
 */
import { useEffect, useState } from "react";
import { Button, Input, Modal } from "@prismshadow/penguin-ui";
import { ApiFailure, get, put } from "./api.js";
import { ErrorNotice } from "./job-line.js";
import type { Strings } from "./strings.js";
import type { Settings } from "./types.js";

type Key = keyof Settings;

const GROUPS: readonly { title: keyof Strings["settings"]["groups"]; keys: readonly Key[] }[] = [
  { title: "storage", keys: ["runRoot", "packageDir", "uvPath"] },
  { title: "image", keys: ["image", "imageDigest", "trainGpu", "serveGpu"] },
  { title: "model", keys: ["baseModelPath", "baseModelId"] },
  { title: "secrets", keys: ["keyFile", "hfEndpoint", "hfHome", "downloadProxy"] },
  { title: "budgets", keys: ["labelBudgetCny", "liveBudgetCny"] },
  { title: "ports", keys: ["apiPort", "gatewayPort"] },
];

const NUMERIC: ReadonlySet<Key> = new Set(["trainGpu", "serveGpu", "labelBudgetCny", "liveBudgetCny", "apiPort", "gatewayPort"]);

export function SettingsDialog({ s, open, onClose, onSaved }: { s: Strings; open: boolean; onClose: () => void; onSaved: () => void }) {
  const [loaded, setLoaded] = useState<{ settings: Settings; defaults: Settings } | null>(null);
  const [draft, setDraft] = useState<Partial<Record<Key, string>>>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    void get<{ settings: Settings; defaults: Settings }>("/settings").then(
      (body) => {
        setLoaded(body);
        setDraft(Object.fromEntries(Object.entries(body.settings).map(([k, v]) => [k, String(v)])) as Partial<Record<Key, string>>);
      },
      (e: unknown) => setError({ message: e instanceof Error ? e.message : String(e) }),
    );
  }, [open]);

  const save = async () => {
    if (!loaded) return;
    const patch: Record<string, unknown> = {};
    for (const [key, text] of Object.entries(draft) as [Key, string][]) {
      const current = String(loaded.settings[key]);
      if (text === current) continue;
      if (text === "" && NUMERIC.has(key)) patch[key] = null;
      else patch[key] = NUMERIC.has(key) ? Number(text) : text;
    }
    setSaving(true);
    setError(null);
    try {
      await put("/settings", patch);
      onSaved();
      onClose();
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setSaving(false);
    }
  };

  const hint = (key: Key): string | undefined =>
    key === "keyFile" ? s.settings.hints.keyFile : key === "hfHome" ? s.settings.hints.hfHome : key === "packageDir" ? s.settings.hints.packageDir : key === "uvPath" ? s.settings.hints.uvPath : undefined;

  return (
    <Modal
      open={open}
      title={s.settings.title}
      onClose={onClose}
      closeLabel={s.train.close}
      footer={
        <>
          <Button size="sm" variant="secondary" onClick={onClose}>
            {s.settings.cancel}
          </Button>
          <Button size="sm" variant="primary" onClick={() => void save()} loading={saving} disabled={!loaded}>
            {s.settings.save}
          </Button>
        </>
      }
    >
      <div className="rl-settings">
        <ErrorNotice s={s} error={error} />
        {GROUPS.map((group) => (
          <fieldset key={group.title} className="rl-settings-group">
            <legend className="rl-settings-legend">{s.settings.groups[group.title]}</legend>
            {group.keys.map((key) => (
              <Input
                key={key}
                size="sm"
                label={s.settings.fields[key]}
                hint={hint(key)}
                value={draft[key] ?? ""}
                placeholder={loaded ? String(loaded.defaults[key]) : ""}
                inputMode={NUMERIC.has(key) ? "decimal" : undefined}
                spellCheck={false}
                onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))}
              />
            ))}
          </fieldset>
        ))}
      </div>
    </Modal>
  );
}
