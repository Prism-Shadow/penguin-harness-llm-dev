/**
 * The environment, as one quiet line under the composer: the GPUs (which run holds each, in the
 * tooltip) and what runs start with; or, while this computer cannot start runs yet, what is
 * missing and 「让 AI 准备环境」, which has the Agent pull or build the image — its progress and its
 * answer under the line. A checklist cannot be confirmed until the line is ready.
 */
import type { ReactNode } from "react";
import { Button, GlyphIcon, ICONS, StatusMark } from "@prismshadow/penguin-ui";
import { post } from "./api.js";
import { AssistPanel, AssistSummary, useAssist } from "./assist-panel.js";
import { useStored } from "./hooks.js";
import type { ChatModel } from "./sdk.js";
import { gb } from "./strings.js";
import type { Strings } from "./strings.js";
import type { AssistView, EnvReport } from "./types.js";

const isId = (v: unknown): v is string | null => v === null || typeof v === "string";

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

export function EnvLine({ s, env, refreshEnv, model }: { s: Strings; env: EnvReport | null; refreshEnv: () => void; model: ChatModel | null }) {
  const [prepareId, setPrepareId] = useStored<string | null>("lf-prepare-assist", () => null, isId);
  const prepare = useAssist(prepareId, () => refreshEnv());
  const preparing = prepare.result?.assist.status === "running";

  const askPrepare = async () => {
    try {
      const { assist } = await post<{ assist: AssistView }>("/assists", { kind: "prepare", lang: s.lang, model: model ?? undefined });
      setPrepareId(assist.id);
    } catch {
      // The line stays as it is; the button can be pressed again.
    }
  };

  let line: ReactNode;
  if (env === null) line = <StatusMark glyph={ICONS.hourglass} label={s.env.checking} />;
  else if (!env.ready) {
    line = (
      <>
        <StatusMark
          glyph={env.missing === "checking_image" ? ICONS.hourglass : ICONS.triangleAlert}
          tone={env.missing === "checking_image" ? "attention" : "danger"}
          label={s.env.missing[env.missing ?? "no_runner"]}
          hint={env.gpus.length > 0 ? gpuDetails(s, env) : undefined}
        />
        {env.missing !== "checking_image" && !preparing ? (
          <Button size="sm" variant="secondary" onClick={() => void askPrepare()} leading={<GlyphIcon d={ICONS.sparkles} />}>
            {s.env.prepare}
          </Button>
        ) : null}
      </>
    );
  } else {
    const runner = env.runner === "cli" ? s.env.cli : env.image !== null ? s.env.docker(env.image.name) : "";
    line = (
      <>
        <StatusMark glyph={ICONS.chip} label={s.env.summary(gpuSummary(s, env), runner)} hint={gpuDetails(s, env)} />
        {env.hub.reachable === false ? <StatusMark glyph={ICONS.globe} tone="attention" label={s.env.hubDown} wordless /> : null}
      </>
    );
  }
  return (
    <div className="lf-env">
      <div className="lf-env-line">{line}</div>
      {prepareId !== null ? (
        <AssistPanel s={s} state={prepare} working={s.assist.preparing} done={(r) => (r.assist.answer ? <AssistSummary text={r.assist.answer} /> : null)} />
      ) : null}
    </div>
  );
}
