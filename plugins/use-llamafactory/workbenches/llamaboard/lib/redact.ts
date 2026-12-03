/**
 * Strings that look like credentials, replaced before a log line leaves the handler: bearer
 * tokens, Hugging Face tokens, `sk-` style keys and `token=` / `api_key:` assignments. LlamaFactory
 * prints none of these; this is the second line of defence against a command that does.
 */
const SECRET_PATTERNS: readonly RegExp[] = [
  /(authorization:\s*bearer\s+)[^\s"']+/gi,
  /(bearer\s+)[A-Za-z0-9._~+/=-]{16,}/gi,
  /\b(hf_)[A-Za-z0-9]{20,}/g,
  /\b(sk-)[A-Za-z0-9_-]{12,}/g,
  /((?:api[_-]?key|token|secret|password)\s*[=:]\s*["']?)[A-Za-z0-9._~+/=-]{12,}/gi,
];

export function redact(text: string): string {
  let out = text;
  for (const pattern of SECRET_PATTERNS) out = out.replace(pattern, "$1[redacted]");
  return out;
}
