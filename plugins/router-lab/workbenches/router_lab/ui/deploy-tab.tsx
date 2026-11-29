/**
 * Deploy & Test: start and stop the router model (LlamaFactory `api` on the serve GPU) and the
 * gateway in front of it; the gateway's URL with copyable calls; the playground, which shows
 * for one question the score, the tier that answered, its reasoning tokens, the answer, its latency,
 * cost and what the high-effort tier would
 * have cost; the gateway's cumulative stats; and a live replay of test questions that stays
 * inside the live-test budget.
 */
import { useState } from "react";
import {
  Badge,
  Button,
  CodeBlock,
  EmptyState,
  Input,
  KeyValue,
  KeyValueRow,
  RuledSection,
  StatTile,
  Textarea,
} from "@prismshadow/penguin-ui";
import type { TabProps } from "./app.js";
import { ApiFailure, get, post } from "./api.js";
import { cny, DASH, fixed, int, ms, pct } from "./format.js";
import { usePoll } from "./hooks.js";
import { ErrorNotice, JobLine } from "./job-line.js";
import { effortLabel, tierLabel } from "./strings.js";
import type { AskResult, DeployStatus, Job } from "./types.js";

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
/** The pipeline states `savings_pct` in percent. */
const fromPercent = (v: number | null) => (v === null ? null : v / 100);

function snippets(url: string) {
  const curl = [
    `curl ${url}/v1/chat/completions \\`,
    `  -H 'content-type: application/json' \\`,
    `  -d '{"model": "router-lab", "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'`,
  ].join("\n");
  const python = [
    "from openai import OpenAI",
    "",
    `client = OpenAI(base_url="${url}/v1", api_key="unused")`,
    'reply = client.chat.completions.create(model="router-lab", messages=[{"role": "user", "content": "What is 17 * 23?"}])',
    "print(reply.model_extra.get(\"router\"), reply.choices[0].message.content)",
  ].join("\n");
  return { curl, python };
}

export function DeployTab({ s, t, overview, selection, checkpoints, refresh }: TabProps) {
  const [status, refreshStatus] = usePoll(() => get<DeployStatus>("/deploy"), 4000, []);
  const [threshold, setThreshold] = useState("0.5");
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState<AskResult | null>(null);
  const [replayN, setReplayN] = useState("10");
  const [busy, setBusy] = useState<"deploy" | "stop" | "ask" | "replay" | null>(null);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);
  const ckpt = checkpoints.find((c) => c.name === selection.checkpoint);

  const act = async (what: NonNullable<typeof busy>, fn: () => Promise<void>) => {
    setBusy(what);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setBusy(null);
      refreshStatus();
      refresh();
    }
  };

  const st = status.state === "ready" ? status.value : null;
  const deployed = st?.deploy ?? null;
  // The replays of the deployed run (or of the run on screen when nothing is deployed).
  const replayRun = st?.deploy?.run ?? selection.run;
  const replays = overview.jobs.filter((j) => j.kind === "replay" && j.run === replayRun);
  const replay: Job | undefined = replays[replays.length - 1];
  const live = st?.live ?? overview.live;
  const stats = st?.stats ?? null;
  const statSpent = num(stats?.spend_cny);
  const statIfStrong = num(stats?.spend_if_all_strong_cny) ?? num(stats?.spend_if_all_high_cny) ?? num(stats?.spend_if_all_hy4_cny);
  const statRequests = num(stats?.requests);
  const replayResult = replay?.result ?? replay?.progress ?? null;
  const cfg = overview.settings;
  const tierPair = s.deploy.tierPair(tierLabel(s.lang, cfg.tiers.cheap), tierLabel(s.lang, cfg.tiers.strong));

  return (
    <div className="rl-stack">
      <RuledSection title={s.deploy.title}>
        {deployed ? (
          <div className="rl-stack">
            <KeyValue>
              <KeyValueRow label={s.top.checkpoint}>{`${deployed.run} / ${deployed.checkpoint}`}</KeyValueRow>
              <KeyValueRow label={s.deploy.threshold}>{fixed(deployed.threshold, 2)}</KeyValueRow>
              <KeyValueRow label={s.deploy.tiers}>{tierPair}</KeyValueRow>
              <KeyValueRow label={s.deploy.api}>
                <Badge tone={st?.health.api && st.ready ? "success" : st?.api?.status === "running" ? "attention" : "danger"}>
                  {st?.health.api && st.ready ? s.deploy.healthy : st?.api?.status === "running" ? s.deploy.starting : s.status[st?.api?.status ?? "lost"]}
                </Badge>
              </KeyValueRow>
              <KeyValueRow label={s.deploy.gateway}>
                <Badge tone={st?.health.gateway ? "success" : st?.gateway?.status === "running" ? "attention" : "danger"}>
                  {st?.health.gateway ? s.deploy.healthy : st?.gateway?.status === "running" ? s.deploy.starting : s.status[st?.gateway?.status ?? "lost"]}
                </Badge>
              </KeyValueRow>
              <KeyValueRow label={s.deploy.url} mono>
                {st?.url ?? DASH}
              </KeyValueRow>
            </KeyValue>
            {st?.api ? <JobLine s={s} job={st.api} onChange={refreshStatus} showAbort={false} /> : null}
            {st?.gateway ? <JobLine s={s} job={st.gateway} onChange={refreshStatus} showAbort={false} /> : null}
            <div className="rl-actions">
              <Button size="sm" variant="secondary" loading={busy === "stop"} onClick={() => void act("stop", async () => void (await post("/deploy/stop")))}>
                {s.deploy.stop}
              </Button>
            </div>
            {st?.url ? (
              <>
                <h3 className="rl-h3">{s.deploy.snippets}</h3>
                <CodeBlock language="bash" code={snippets(st.url).curl} copyLabel={s.deploy.copyCurl} />
                <CodeBlock language="python" code={snippets(st.url).python} copyLabel={s.deploy.copyPython} />
              </>
            ) : null}
          </div>
        ) : (
          <div className="rl-stack">
            <p className="rl-muted">{s.deploy.notDeployed(t)}</p>
            <KeyValue>
              <KeyValueRow label={s.deploy.tiers}>{tierPair}</KeyValueRow>
            </KeyValue>
            <div className="rl-grid rl-grid-4">
              <Input size="sm" label={s.top.checkpoint} value={ckpt?.name ?? DASH} readOnly />
              <Input size="sm" label={s.deploy.threshold} value={threshold} inputMode="decimal" onChange={(e) => setThreshold(e.target.value)} />
            </div>
            <div className="rl-actions">
              <Button
                size="sm"
                variant="primary"
                disabled={!ckpt?.complete || !selection.run}
                loading={busy === "deploy"}
                onClick={() => void act("deploy", async () => void (await post("/deploy", { run: selection.run, checkpoint: ckpt?.name, threshold: Number(threshold) })))}
              >
                {s.deploy.start}
              </Button>
            </div>
          </div>
        )}
        <ErrorNotice s={s} error={error} />
      </RuledSection>

      <RuledSection title={s.deploy.playground} actions={<span className="rl-muted rl-num">{s.deploy.liveBudget}: {s.deploy.liveBudgetOf(cny(live.spentCny, 3), cny(live.budgetCny, 0))}</span>}>
        {st?.ready ? (
          <div className="rl-stack">
            <Textarea size="sm" label={s.deploy.question} placeholder={s.deploy.questionPlaceholder} rows={3} value={question} onChange={(e) => setQuestion(e.target.value)} />
            <div className="rl-actions">
              <Button
                size="sm"
                variant="primary"
                disabled={question.trim() === ""}
                loading={busy === "ask"}
                loadingLabel={s.deploy.asking}
                onClick={() => void act("ask", async () => setAsked(await post<AskResult>("/playground/ask", { question })))}
              >
                {s.deploy.ask}
              </Button>
            </div>
            {asked ? (
              <div className="rl-stack">
                <div className="rl-tiles">
                  <StatTile label={s.deploy.score} value={fixed(asked.score, 2)} detail={asked.threshold !== null ? s.evaluate.thresholdUsed(fixed(asked.threshold, 2)) : undefined} />
                  <StatTile
                    label={s.deploy.tier}
                    value={asked.tier ? effortLabel(s.lang, cfg.tiers[asked.tier].reasoning_effort) : (asked.model ?? DASH)}
                    detail={asked.tier ? cfg.tiers[asked.tier].name : undefined}
                  />
                  <StatTile
                    label={s.deploy.reasoningTokens}
                    value={int(asked.reasoningTokens)}
                    detail={asked.promptTokens !== null && asked.completionTokens !== null ? s.deploy.tokensDetail(int(asked.promptTokens), int(asked.completionTokens)) : undefined}
                  />
                  <StatTile label={s.deploy.latency} value={ms(asked.latencyMs)} />
                  <StatTile label={s.deploy.cost} value={cny(asked.costCny, 4)} />
                  <StatTile label={s.deploy.costIfStrong(t)} value={cny(asked.costIfStrongCny, 4)} />
                </div>
                <h3 className="rl-h3">{s.deploy.answer}</h3>
                <pre className="rl-answer">{asked.answer}</pre>
              </div>
            ) : null}
          </div>
        ) : (
          <EmptyState title={s.deploy.needDeploy} dashed />
        )}
      </RuledSection>

      <RuledSection title={s.deploy.stats}>
        <div className="rl-tiles">
          <StatTile label={s.deploy.requests} value={int(statRequests)} />
          <StatTile label={s.deploy.spend} value={cny(statSpent, 4)} />
          <StatTile label={s.deploy.ifStrong(t)} value={cny(statIfStrong, 4)} />
          <StatTile
            label={s.deploy.saved}
            value={statSpent !== null && statIfStrong !== null ? cny(statIfStrong - statSpent, 4) : DASH}
            detail={statSpent !== null && statIfStrong ? pct((statIfStrong - statSpent) / statIfStrong) : undefined}
          />
        </div>
      </RuledSection>

      <RuledSection title={s.deploy.replay}>
        <div className="rl-grid rl-grid-4">
          <Input size="sm" label={s.deploy.replayN} value={replayN} inputMode="numeric" onChange={(e) => setReplayN(e.target.value)} />
        </div>
        <div className="rl-actions">
          <Button
            size="sm"
            variant="secondary"
            disabled={!st?.ready || replay?.status === "running"}
            loading={busy === "replay"}
            onClick={() => void act("replay", async () => void (await post("/playground/replay", { n: Number(replayN) })))}
          >
            {s.deploy.replayStart}
          </Button>
        </div>
        {replay ? <JobLine s={s} job={replay} onChange={refresh} budgetCny={live.budgetCny} /> : null}
        {replayResult ? (
          <div className="rl-tiles">
            <StatTile
              label={s.deploy.replayAcc}
              value={pct(num(replayResult.accuracy))}
              detail={[
                num(replayResult.recorded_strong_accuracy) !== null ? s.deploy.recordedStrong(t, pct(num(replayResult.recorded_strong_accuracy))) : null,
                (num(replayResult.failed) ?? 0) > 0 ? s.deploy.replayFailed(num(replayResult.failed)!) : null,
              ]
                .filter((x) => x !== null)
                .join(s.lang === "zh" ? "；" : "; ") || undefined}
            />
            <StatTile label={s.deploy.spend} value={cny(num(replayResult.spent_cny), 4)} />
            <StatTile label={s.deploy.ifStrong(t)} value={cny(num(replayResult.if_strong_cny), 4)} />
            <StatTile label={s.deploy.replaySavings} value={pct(fromPercent(num(replayResult.savings_pct)))} />
          </div>
        ) : null}
      </RuledSection>
    </div>
  );
}
