/**
 * The user's datasets: uploaded from the launch form or put in the folder by the Agent.
 *
 * Given a .json or .jsonl file of training rows,
 * when the user uploads it (or the Agent drops it into the datasets folder),
 * then the handler tells its format from its rows, counts them, shows three, registers it in the
 * folder's dataset_info.json with the columns LlamaFactory needs, and a run can use it by name;
 * a file that is too large, not JSON or not a format LlamaFactory reads is refused, saying why.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { detectFormat, UPLOAD_LIMIT_BYTES } from "../workbenches/llamaboard/lib/datasets.js";
import { FORM_YAML, Studio } from "./helpers.js";

const bytes = (text: string) => new TextEncoder().encode(text);
const jsonl = (rows: unknown[]) => rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
const upload = (st: Studio, name: string, content: string | Uint8Array) =>
  st.call("POST", "/datasets", { query: { name }, bytes: typeof content === "string" ? bytes(content) : content });
const info = (st: Studio) => JSON.parse(fs.readFileSync(path.join(st.datasetsDir, "dataset_info.json"), "utf8"));

const chats = Array.from({ length: 12 }, (_, i) => ({
  messages: [
    { role: "system", content: "You are a helpful support agent." },
    { role: "user", content: `My order ${i} is late` },
    { role: "assistant", content: `Sorry about order ${i}; let me check.` },
  ],
}));

describe("an upload", () => {
  it("detects OpenAI messages, counts the rows, shows three and registers the columns LlamaFactory needs", async () => {
    const st = await new Studio().ready();
    const res = await upload(st, "Support Chats.jsonl", jsonl(chats));
    expect(res.status).toBe(201);
    expect(res.body).toMatchObject({ name: "Support_Chats", format: "openai", rows: 12 });
    expect(res.body.samples).toHaveLength(3);
    expect(res.body.samples[0]).toEqual(["My order 0 is late", "Sorry about order 0; let me check."]);
    expect(info(st).Support_Chats).toEqual({
      file_name: "Support_Chats.jsonl",
      formatting: "sharegpt",
      columns: { messages: "messages" },
      tags: { role_tag: "role", content_tag: "content", user_tag: "user", assistant_tag: "assistant", system_tag: "system" },
    });
    expect((await st.get("/datasets")).body.user).toContainEqual({ name: "Support_Chats", source: "user", format: "openai", rows: 12, stages: ["sft"] });
  });

  it("tells alpaca, ShareGPT, preference pairs and plain text apart", () => {
    expect(detectFormat([{ instruction: "q", input: "", output: "a" }])?.entry).toEqual({ columns: { prompt: "instruction", query: "input", response: "output" } });
    expect(detectFormat([{ conversations: [{ from: "human", value: "q" }, { from: "gpt", value: "a" }] }])?.format).toBe("sharegpt");
    expect(detectFormat([{ instruction: "q", chosen: "good", rejected: "bad" }])?.format).toBe("preference");
    expect(detectFormat([{ text: "a paragraph" }])?.format).toBe("text");
    expect(detectFormat([{ question: "q", answer: "a" }])).toBeNull();
  });

  it("keeps an existing dataset: a second file of the same name gets a new one", async () => {
    const st = await new Studio().ready();
    const rows = JSON.stringify([{ instruction: "q", input: "", output: "a" }]);
    expect((await upload(st, "faq.json", rows)).body.name).toBe("faq");
    expect((await upload(st, "faq.json", rows)).body.name).toBe("faq_2");
    expect(Object.keys(info(st))).toEqual(["faq", "faq_2"]);
  });

  it("refuses a file too large to upload, one that is not JSON, and rows of an unknown format", async () => {
    const st = await new Studio().ready();
    expect(await upload(st, "big.jsonl", new Uint8Array(UPLOAD_LIMIT_BYTES + 1))).toMatchObject({ status: 400, body: { error: { code: "upload_too_large" } } });
    expect(await upload(st, "broken.json", "[{")).toMatchObject({ status: 400, body: { error: { code: "upload_not_json" } } });
    expect(await upload(st, "odd.jsonl", jsonl([{ question: "q", answer: "a" }]))).toMatchObject({ status: 400, body: { error: { code: "upload_unknown_format" } } });
    expect(await upload(st, "notes.txt", "hello")).toMatchObject({ status: 400, body: { error: { code: "upload_bad_name" } } });
    expect(fs.readdirSync(st.datasetsDir)).toEqual([]);
  });
});

describe("a dataset the Agent put in the folder", () => {
  it("shows up, and is registered when a run first uses it", async () => {
    const st = await new Studio().ready();
    fs.writeFileSync(path.join(st.datasetsDir, "agent_made.json"), JSON.stringify([{ instruction: "q", input: "", output: "a" }, { instruction: "q2", input: "", output: "a2" }]));
    expect((await st.get("/datasets")).body.user).toContainEqual(expect.objectContaining({ name: "agent_made", format: "alpaca", rows: 2, unregistered: true }));
    const yaml = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: agent_made");
    expect((await st.launch("uses-it", [0], yaml)).status).toBe(201);
    expect(info(st).agent_made).toMatchObject({ file_name: "agent_made.json" });
    expect(st.read("uses-it", "config.yaml")).toContain(`dataset_dir: '${st.datasetsDir}'`);
  });

  it("never reads a file through a link", async () => {
    const st = await new Studio().ready();
    const outside = path.join(st.dataDir, "secret.json");
    fs.writeFileSync(outside, JSON.stringify([{ instruction: "secret", input: "", output: "x" }]));
    fs.symlinkSync(outside, path.join(st.datasetsDir, "linked.json"));
    fs.writeFileSync(path.join(st.datasetsDir, "dataset_info.json"), JSON.stringify({ linked: { file_name: "linked.json" } }));
    expect((await st.get("/datasets")).body.user).toEqual([]);
    expect((await st.get("/datasets/linked")).status).toBe(404);
  });
});
