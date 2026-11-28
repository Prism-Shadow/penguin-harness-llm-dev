/**
 * The settings form: every path, image, GPU, port and budget the jobs use, and the two tiers the
 * router chooses between, grouped, each field showing its default as the placeholder. Saved on
 * Save; Cancel leaves the saved ones as they were.
 */
import { useEffect, useState } from "react";
import { Button, Input, Modal, Select } from "@prismshadow/penguin-ui";
import { ApiFailure, get, put } from "./api.js";
import { ErrorNotice } from "./job-line.js";
import type { Strings } from "./strings.js";
import { tierLabel } from "./strings.js";
import type { Settings, Tier, Tiers } from "./types.js";

type Key = Exclude<keyof Settings, "tiers">;
type TierName = keyof Tiers;
type TierDraft = Record<"name" | "model" | "reasoning_effort" | "baseUrl" | "keyFile" | "inputMiss" | "inputHit" | "output", string>;

const GROUPS: readonly { title: keyof Strings["settings"]["groups"]; keys: readonly Key[] }[] = [
  { title: "storage", keys: ["runRoot", "packageDir", "uvPath"] },
  { title: "image", keys: ["image", "imageDigest", "trainGpu", "serveGpu"] },
  { title: "model", keys: ["baseModelPath", "baseModelId"] },
  { title: "secrets", keys: ["hfEndpoint", "hfHome", "downloadProxy"] },
  { title: "budgets", keys: ["labelBudgetCny", "liveBudgetCny"] },
  { title: "ports", keys: ["apiPort", "gatewayPort"] },
];

const NUMERIC: ReadonlySet<Key> = new Set(["trainGpu", "serveGpu", "labelBudgetCny", "liveBudgetCny", "apiPort", "gatewayPort"]);
const EFFORTS = ["low", "high", "medium", "minimal", "none", "default"] as const;

const tierDraft = (t: Tier): TierDraft => ({
  name: t.name,
  model: t.model,
  reasoning_effort: t.reasoning_effort,
  baseUrl: t.baseUrl,
  keyFile: t.keyFile,
  inputMiss: String(t.prices.inputMiss),
  inputHit: String(t.prices.inputHit),
  output: String(t.prices.output),
});

/** The fields of a tier that changed, as a patch the handler merges. */
function tierPatch(before: Tier, draft: TierDraft): Record<string, unknown> | null {
  const out: Record<string, unknown> = {};
  for (const key of ["name", "model", "reasoning_effort", "baseUrl", "keyFile"] as const) if (draft[key] !== String(before[key])) out[key] = draft[key];
  const prices: Record<string, number> = {};
  for (const key of ["inputMiss", "inputHit", "output"] as const) if (draft[key] !== String(before.prices[key])) prices[key] = Number(draft[key]);
  if (Object.keys(prices).length > 0) out.prices = prices;
  return Object.keys(out).length > 0 ? out : null;
}

export function SettingsDialog({ s, open, onClose, onSaved }: { s: Strings; open: boolean; onClose: () => void; onSaved: () => void }) {
  const [loaded, setLoaded] = useState<{ settings: Settings; defaults: Settings; tierPresets?: Record<string, Tiers> } | null>(null);
  const [draft, setDraft] = useState<Partial<Record<Key, string>>>({});
  const [tiers, setTiers] = useState<Record<TierName, TierDraft> | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    void get<{ settings: Settings; defaults: Settings; tierPresets?: Record<string, Tiers> }>("/settings").then(
      (body) => {
        setLoaded(body);
        const { tiers: t, ...flat } = body.settings;
        setDraft(Object.fromEntries(Object.entries(flat).map(([k, v]) => [k, String(v)])) as Partial<Record<Key, string>>);
        setTiers({ cheap: tierDraft(t.cheap), strong: tierDraft(t.strong) });
      },
      (e: unknown) => setError({ message: e instanceof Error ? e.message : String(e) }),
    );
  }, [open]);

  const save = async () => {
    if (!loaded || !tiers) return;
    const patch: Record<string, unknown> = {};
    for (const [key, text] of Object.entries(draft) as [Key, string][]) {
      const current = String(loaded.settings[key]);
      if (text === current) continue;
      if (text === "" && NUMERIC.has(key)) patch[key] = null;
      else patch[key] = NUMERIC.has(key) ? Number(text) : text;
    }
    const tierChanges: Record<string, unknown> = {};
    for (const name of ["cheap", "strong"] as const) {
      const change = tierPatch(loaded.settings.tiers[name], tiers[name]);
      if (change) tierChanges[name] = change;
    }
    if (Object.keys(tierChanges).length > 0) patch.tiers = tierChanges;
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
    key === "hfHome" ? s.settings.hints.hfHome : key === "packageDir" ? s.settings.hints.packageDir : key === "uvPath" ? s.settings.hints.uvPath : undefined;
  const setTier = (name: TierName, key: keyof TierDraft, value: string) => setTiers((t) => (t ? { ...t, [name]: { ...t[name], [key]: value } } : t));
  const presets = loaded?.tierPresets ?? {};
  // The preset the drafts match, if any, key files aside (they belong to the machine): picking one
  // fills both tiers and keeps a tier's key file when its provider stays the same.
  const sansKey = (d: TierDraft) => JSON.stringify({ ...d, keyFile: "" });
  const matching = Object.entries(presets).find(
    ([, p]) => tiers && (["cheap", "strong"] as const).every((n) => sansKey(tierDraft(p[n])) === sansKey(tiers[n])),
  )?.[0];
  const pick = (p: Tiers) =>
    setTiers((current) => {
      const fill = (n: TierName) => {
        const next = tierDraft(p[n]);
        const keep = current && loaded && loaded.settings.tiers[n].provider === p[n].provider;
        return keep ? { ...next, keyFile: current[n].keyFile } : next;
      };
      return { cheap: fill("cheap"), strong: fill("strong") };
    });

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
        {tiers && Object.keys(presets).length > 0 ? (
          <Select
            size="sm"
            label={s.settings.preset}
            value={matching ?? ""}
            onChange={(e) => {
              const p = presets[e.target.value];
              if (p) pick(p);
            }}
          >
            {matching === undefined ? <option value="">{s.settings.presetCustom}</option> : null}
            {Object.entries(presets).map(([key, p]) => (
              <option key={key} value={key}>
                {`${tierLabel(s.lang, p.cheap)} / ${tierLabel(s.lang, p.strong)}`}
              </option>
            ))}
          </Select>
        ) : null}
        {tiers
          ? (["cheap", "strong"] as const).map((name) => (
              <fieldset key={name} className="rl-settings-group">
                <legend className="rl-settings-legend">{s.settings.tierTitles[name]}</legend>
                <Input size="sm" label={s.settings.tierFields.name} value={tiers[name].name} onChange={(e) => setTier(name, "name", e.target.value)} />
                <div className="rl-grid rl-grid-2">
                  <Input size="sm" label={s.settings.tierFields.model} value={tiers[name].model} spellCheck={false} onChange={(e) => setTier(name, "model", e.target.value)} />
                  <Select size="sm" label={s.settings.tierFields.reasoning_effort} value={tiers[name].reasoning_effort} onChange={(e) => setTier(name, "reasoning_effort", e.target.value)}>
                    {EFFORTS.map((effort) => (
                      <option key={effort} value={effort}>
                        {effort}
                      </option>
                    ))}
                  </Select>
                </div>
                <span className="rl-muted">{s.settings.hints.reasoning}</span>
                <Input size="sm" label={s.settings.tierFields.baseUrl} value={tiers[name].baseUrl} spellCheck={false} onChange={(e) => setTier(name, "baseUrl", e.target.value)} />
                <Input size="sm" label={s.settings.tierFields.keyFile} hint={s.settings.hints.keyFile} value={tiers[name].keyFile} spellCheck={false} onChange={(e) => setTier(name, "keyFile", e.target.value)} />
                <span className="rl-label">{s.settings.tierFields.prices}</span>
                <div className="rl-grid rl-grid-3">
                  {(["inputMiss", "inputHit", "output"] as const).map((key) => (
                    <Input key={key} size="sm" aria-label={`${s.settings.tierFields.prices} ${key}`} value={tiers[name][key]} inputMode="decimal" onChange={(e) => setTier(name, key, e.target.value)} />
                  ))}
                </div>
              </fieldset>
            ))
          : null}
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
