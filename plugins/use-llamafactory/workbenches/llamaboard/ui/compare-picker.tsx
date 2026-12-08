/**
 * Which runs the curves overlay: the task's own run, then any others the user adds from 「对比」 —
 * a small popover with a search box over the runs that have curves — each a chip that can be
 * removed. Each run keeps its line colour as its chip's swatch.
 */
import { useState } from "react";
import { Button, Dropdown, GlyphIcon, ICONS, InlineIconButton, SearchInput } from "@prismshadow/penguin-ui";
import type { Strings } from "./strings.js";
import type { RunSummary } from "./types.js";

export function ComparePicker({
  s,
  runs,
  current,
  chosen,
  setChosen,
  color,
}: {
  s: Strings;
  runs: RunSummary[];
  current: string;
  /** The runs drawn, the current one first. */
  chosen: string[];
  setChosen: (next: string[]) => void;
  color: (i: number) => string;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const candidates = runs.filter((r) => r.files.trainerLog && !chosen.includes(r.name) && (q === "" || r.name.toLowerCase().includes(q))).slice(0, 50);

  return (
    <div className="lf-compare">
      {chosen.map((name, i) => (
        <span key={name} className="lf-compare-chip">
          <span className="lf-swatch" style={{ background: color(i) }} />
          <span className="lf-mono">{name}</span>
          {name !== current ? (
            <InlineIconButton label={s.compare.remove(name)} onClick={() => setChosen(chosen.filter((n) => n !== name))}>
              <GlyphIcon d={ICONS.cross} />
            </InlineIconButton>
          ) : null}
        </span>
      ))}
      <Dropdown
        open={open}
        setOpen={(v) => {
          setOpen(v);
          if (!v) setQuery("");
        }}
        button={
          <Button size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen(!open)} leading={<GlyphIcon d={ICONS.plus} />}>
            {s.compare.add}
          </Button>
        }
      >
        <div className="lf-picker">
          <SearchInput value={query} onChange={setQuery} placeholder={s.compare.search} aria-label={s.compare.search} size="sm" />
          {candidates.length === 0 ? (
            <p className="lf-muted lf-picker-empty">{s.compare.none}</p>
          ) : (
            <ul className="lf-picker-list">
              {candidates.map((r) => (
                <li key={r.name}>
                  <button
                    type="button"
                    className="lf-picker-row"
                    onClick={() => {
                      setChosen([...chosen, r.name]);
                      setOpen(false);
                      setQuery("");
                    }}
                  >
                    <span className="lf-mono">{r.name}</span>
                    <span className="lf-muted">{r.model?.split("/").pop() ?? ""}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </Dropdown>
    </div>
  );
}
