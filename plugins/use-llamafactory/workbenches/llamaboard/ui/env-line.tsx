/**
 * The environment's one line on the launch page: the GPUs and what runs start with when a run
 * can start; otherwise the one thing missing, with 「让 AI 准备环境」 — an AI assist that pulls or
 * builds the image (the details sit in the tooltip, never on the line).
 */
import { Button, GlyphIcon, ICONS, StatusMark } from "@prismshadow/penguin-ui";
import { AssistPanel, useAssist } from "./assist-panel.js";
import { gb } from "./strings.js";
import type { Strings } from "./strings.js";
import type { EnvReport } from "./types.js";

function gpuSummary(s: Strings, env: EnvReport): string {
  const names = [...new Set(env.gpus.map((g) => g.name))];
  return names.map((name) => s.env.gpusLine(env.gpus.filter((g) => g.name === name).length, name)).join(", ");
}

function details(s: Strings, env: EnvReport): string {
  return env.gpus
    .map((g) => {
      const use = g.run !== null ? ` · ${s.field.gpuHeldBy(g.run)}` : g.external ? ` · ${s.field.gpuInUse}` : "";
      return `GPU ${g.index} · ${g.name} · ${s.field.gpuMemory(gb(g.memoryUsedMiB), gb(g.memoryTotalMiB))}${use}`;
    })
    .join("\n");
}

export function EnvLine({
  s,
  env,
  prepareId,
  onPrepare,
  onPrepared,
}: {
  s: Strings;
  env: EnvReport | null;
  prepareId: string | null;
  onPrepare: () => void;
  onPrepared: () => void;
}) {
  const prepare = useAssist(prepareId, onPrepared);
  if (env === null) return <StatusMark glyph={ICONS.hourglass} label={s.env.checking} />;
  const runner = env.runner === "cli" ? s.env.cli : env.runner === "docker" && env.image !== null ? s.env.docker(env.image.name) : "";
  const preparing = prepare.result?.assist.status === "running";
  return (
    <div className="lf-stack-tight">
      <div className="lf-env">
        {env.ready ? (
          <StatusMark glyph={ICONS.chip} tone="success" label={s.env.summary(gpuSummary(s, env), runner)} hint={details(s, env)} />
        ) : (
          <StatusMark
            glyph={env.missing === "checking_image" ? ICONS.hourglass : ICONS.triangleAlert}
            tone={env.missing === "checking_image" ? "attention" : "danger"}
            label={s.env.missing[env.missing ?? "no_runner"]}
            hint={env.gpus.length > 0 ? details(s, env) : undefined}
          />
        )}
        {env.ready && env.hub.reachable === false ? <StatusMark glyph={ICONS.globe} tone="attention" label={s.env.hubDown} wordless /> : null}
        {!env.ready && env.missing !== "checking_image" && !preparing ? (
          <Button size="sm" variant="secondary" onClick={onPrepare} leading={<GlyphIcon d={ICONS.sparkles} />}>
            {s.env.prepare}
          </Button>
        ) : null}
      </div>
      {prepareId !== null ? <AssistPanel s={s} state={prepare} /> : null}
    </div>
  );
}
