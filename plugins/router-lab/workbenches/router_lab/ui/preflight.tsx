/**
 * The environment notice above the tabs: hidden while every check passes; otherwise one line per
 * failing check with its fix, and for a missing LlamaFactory image the Build action and why the
 * official image will not do on this GPU.
 */
import { useState } from "react";
import { Button, Notice } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post } from "./api.js";
import { usePoll } from "./hooks.js";
import { ErrorNotice, JobLine } from "./job-line.js";
import type { Strings } from "./strings.js";
import type { Doctor, Job } from "./types.js";

export function Preflight({ s, jobs, onChange }: { s: Strings; jobs: Job[]; onChange: () => void }) {
  const building = jobs.find((j) => j.kind === "image" && j.status === "running");
  const lastBuild = [...jobs].reverse().find((j) => j.kind === "image");
  const [doctor, refresh] = usePoll(() => get<Doctor>("/doctor"), 30_000, [building?.id ?? "", lastBuild?.status ?? ""]);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);
  const [busy, setBusy] = useState(false);
  if (doctor.state !== "ready" || doctor.value.ok) return null;
  const failing = Object.entries(doctor.value.checks).filter(([name, check]) => !check.ok && name !== "baseModel");
  const image = doctor.value.checks.image;
  const build = async () => {
    setBusy(true);
    setError(null);
    try {
      await post("/image/build");
      onChange();
      refresh();
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="rl-preflight">
      <Notice tone="attention" variant="inline" title={s.preflight.title}>
        <ul className="rl-checks">
          {failing.map(([name, check]) => (
            <li key={name}>
              <span className="rl-check-name">{s.preflight.checks[name as keyof Strings["preflight"]["checks"]] ?? name}</span>
              {name === "image" ? (image?.blackwell === true || doctor.value.checks.gpus?.blackwell === true ? s.preflight.imageBlackwell : s.preflight.imageMissing) : String(check.fix ?? "")}
            </li>
          ))}
        </ul>
        {image && !image.ok && !building ? (
          <div className="rl-actions">
            <Button size="sm" variant="primary" loading={busy} onClick={() => void build()}>
              {s.preflight.build}
            </Button>
          </div>
        ) : null}
      </Notice>
      {building ? <JobLine s={s} job={building} onChange={onChange} /> : null}
      {!building && lastBuild && lastBuild.status !== "succeeded" ? <JobLine s={s} job={lastBuild} onChange={onChange} /> : null}
      <ErrorNotice s={s} error={error} />
    </div>
  );
}
