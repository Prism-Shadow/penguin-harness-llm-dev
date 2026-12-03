/**
 * The top-level scalars of a LlamaFactory YAML (`model_name_or_path: Qwen/Qwen3.5-0.8B`), which
 * is all the Runs table needs from it. LlamaFactory's training YAMLs are flat `key: value`
 * mappings; a handler cannot install a YAML library, so this reads exactly that much: lines at
 * column 0, an unquoted value's trailing ` # comment` dropped, matching quotes removed. Nested
 * mappings, lists and block scalars are skipped, never misread as a value.
 */

const KEY = /^([A-Za-z_][\w.-]*)\s*:(?:\s+(.*))?$/;

function scalar(raw: string): string | null {
  const text = raw.trim();
  if (text === "" || text === "|" || text === ">" || text.startsWith("|") || text.startsWith(">")) return null;
  if (text.startsWith("[") || text.startsWith("{") || text.startsWith("&") || text.startsWith("*")) return null;
  const quote = text[0];
  if (quote === '"' || quote === "'") {
    const end = text.indexOf(quote, 1);
    return end > 0 ? text.slice(1, end) : null;
  }
  const comment = text.search(/\s#/);
  const value = (comment >= 0 ? text.slice(0, comment) : text).trim();
  return value === "" || value === "~" || value === "null" ? null : value;
}

export function readFlatYaml(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split(/\r?\n/)) {
    if (line === "" || line.startsWith("#") || /^\s/.test(line)) continue;
    const m = KEY.exec(line);
    if (!m || m[2] === undefined) continue;
    const value = scalar(m[2]);
    if (value !== null) out[m[1]!] = value;
  }
  return out;
}
