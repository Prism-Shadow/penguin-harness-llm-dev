/**
 * Whether a run's model is already in the model cache its runs read, so the checklist can say
 * when its estimated time leaves out a first download. Hugging Face keeps a model `org/name` as
 * `<cache>/hub/models--org--name/snapshots/<revision>/`; a revision folder with files in it means
 * the model came down; no such folder (or no cache folder yet) means it has to come down first.
 * A model that is no Hub id, or a run with no known cache, cannot be told.
 */
import fs from "node:fs";
import path from "node:path";

const HUB_ID = /^[A-Za-z0-9][\w.-]{0,95}\/[A-Za-z0-9][\w.-]{0,95}$/;

/** true: downloaded; false: it has to come down first; null: cannot tell. */
export function modelCached(cache: string | null, model: string): boolean | null {
  if (cache === null || !HUB_ID.test(model)) return null;
  const hub = path.join(cache, "hub");
  const dir = path.join(hub, `models--${model.replace("/", "--")}`, "snapshots");
  let snapshots: string[];
  try {
    if (!fs.statSync(hub).isDirectory()) return null;
  } catch {
    return false;
  }
  try {
    snapshots = fs.readdirSync(dir);
  } catch {
    return false;
  }
  return snapshots.some((rev) => {
    try {
      return fs.readdirSync(path.join(dir, rev)).length > 0;
    } catch {
      return false;
    }
  });
}
