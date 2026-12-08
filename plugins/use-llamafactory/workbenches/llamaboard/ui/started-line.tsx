/**
 * 「已开始训练 <run>」: what a confirmed checklist says once its run started, as a link to the run's
 * task. A plain click moves there inside the page (the app's own navigation, no page load in the
 * frame); the address is the run's task link in the Web App, so it can be copied, or opened in a
 * new tab with a modifier key.
 */
import type { MouseEvent } from "react";
import { GlyphIcon, ICONS } from "@prismshadow/penguin-ui";
import { placeOf, taskPlace } from "./place.js";
import type { Place } from "./place.js";
import type { Strings } from "./strings.js";

export function StartedLine({ s, run, link, go }: { s: Strings; run: string; link: string | null; go: (place: Place) => void }) {
  const open = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    go(taskPlace(run));
  };
  return (
    <p className="lf-started">
      <GlyphIcon d={ICONS.checkCircle} />
      <a className="lf-started-link" href={link ?? `#${placeOf(taskPlace(run))}`} onClick={open}>
        {s.card.started(run)}
      </a>
    </p>
  );
}
