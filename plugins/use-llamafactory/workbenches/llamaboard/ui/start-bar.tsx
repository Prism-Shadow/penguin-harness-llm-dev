/**
 * 「开始训练」 and what stands in its way, right under the plan and kept in view (it sticks to the
 * bottom of the window when the page is longer). Beside the button: why it is off — the computer
 * cannot start runs yet (with 「让 AI 准备环境」), or the first thing wrong with the config, the
 * rest in its tooltip — or, when it can start, the GPUs and what runs start with, quietly.
 */
import type { ReactNode } from "react";
import { Button, GlyphIcon, ICONS, StatusMark } from "@prismshadow/penguin-ui";
import { gb } from "./strings.js";
import type { Strings } from "./strings.js";
import type { EnvReport, Problem } from "./types.js";

function gpuSummary(s: Strings, env: EnvReport): string {
  const names = [...new Set(env.gpus.map((g) => g.name))];
  return names.map((name) => s.env.gpusLine(env.gpus.filter((g) => g.name === name).length, name)).join(", ");
}

function gpuDetails(s: Strings, env: EnvReport): string {
  return env.gpus
    .map((g) => {
      const use = g.run !== null ? ` · ${s.field.gpuHeldBy(g.run)}` : g.external ? ` · ${s.field.gpuInUse}` : "";
      return `GPU ${g.index} · ${g.name} · ${s.field.gpuMemory(gb(g.memoryUsedMiB), gb(g.memoryTotalMiB))}${use}`;
    })
    .join("\n");
}

export function StartBar({
  s,
  env,
  problems,
  starting,
  preparing,
  onStart,
  onPrepare,
}: {
  s: Strings;
  env: EnvReport | null;
  /** What is wrong with the config now (the handler's check). */
  problems: Problem[];
  starting: boolean;
  preparing: boolean;
  onStart: () => void;
  onPrepare: () => void;
}) {
  let reason: ReactNode;
  if (env === null) reason = <StatusMark glyph={ICONS.hourglass} label={s.startBar.checking} />;
  else if (!env.ready) {
    reason = (
      <>
        <StatusMark
          glyph={env.missing === "checking_image" ? ICONS.hourglass : ICONS.triangleAlert}
          tone={env.missing === "checking_image" ? "attention" : "danger"}
          label={s.env.missing[env.missing ?? "no_runner"]}
          hint={env.gpus.length > 0 ? gpuDetails(s, env) : undefined}
        />
        {env.missing !== "checking_image" && !preparing ? (
          <Button size="sm" variant="secondary" onClick={onPrepare} leading={<GlyphIcon d={ICONS.sparkles} />}>
            {s.env.prepare}
          </Button>
        ) : null}
      </>
    );
  } else if (problems.length > 0) {
    const rest = problems.slice(1).map((p) => s.problem(p));
    reason = (
      <span className="lf-start-reason" data-tooltip={rest.length > 0 ? rest.join("\n") : undefined}>
        <StatusMark glyph={ICONS.alertCircle} tone="danger" label={s.problem(problems[0]!)} />
        {rest.length > 0 ? <span className="lf-muted">{s.startBar.more(rest.length)}</span> : null}
      </span>
    );
  } else {
    const runner = env.runner === "cli" ? s.env.cli : env.image !== null ? s.env.docker(env.image.name) : "";
    reason = (
      <>
        <StatusMark glyph={ICONS.chip} label={s.env.summary(gpuSummary(s, env), runner)} hint={gpuDetails(s, env)} />
        {env.hub.reachable === false ? <StatusMark glyph={ICONS.globe} tone="attention" label={s.env.hubDown} wordless /> : null}
      </>
    );
  }
  const canStart = env?.ready === true && problems.length === 0 && !starting;
  return (
    <div className="lf-start-bar">
      <div className="lf-start-why">{reason}</div>
      <Button variant="primary" disabled={!canStart} loading={starting} loadingLabel={s.launch.starting} onClick={onStart} leading={<GlyphIcon d={ICONS.play} />}>
        {s.launch.start}
      </Button>
    </div>
  );
}
