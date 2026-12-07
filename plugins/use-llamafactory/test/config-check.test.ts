/**
 * The check a config goes through before a run starts.
 *
 * Given the YAML the launch form holds (or one an AI assist wrote),
 * when the handler checks it for a run,
 * then only flat LlamaFactory `key: value` lines pass, output_dir is forced to the run's folder,
 * dataset_dir names one of the workbench's two dataset folders, the model is a Hugging Face id,
 * and nothing else names a path outside the run — and the text saved is the user's own, with
 * their comments, but those two lines placed.
 */
import { describe, expect, it } from "vitest";
import { checkConfig, parseFlatYaml, toFormYaml } from "../workbenches/llamaboard/lib/config-check.js";
import type { Placement } from "../workbenches/llamaboard/lib/config-check.js";
import { FORM_YAML } from "./helpers.js";

const at: Placement = {
  runsRoot: "/data/app/data/llamaboard/runs",
  run: "demo",
  datasetsDir: "/data/app/data/llamaboard/datasets",
  builtin: true,
  userDatasets: new Set(["support_chats"]),
};
const codes = (yaml: string, p: Placement = at) => checkConfig(yaml, p).problems.map((x) => x.code);
const withLine = (line: string) => `${FORM_YAML}${line}\n`;

describe("what passes", () => {
  it("saves the user's text with output_dir forced to the run's folder and dataset_dir placed", () => {
    const yaml = withLine("output_dir: /tmp/elsewhere  # ignored").replace("max_samples: 200", "max_samples: 200  # keep it small");
    const { problems, saved } = checkConfig(yaml, at);
    expect(problems).toEqual([]);
    expect(saved).toContain("max_samples: 200  # keep it small");
    expect(saved).toContain("output_dir: '/data/app/data/llamaboard/runs/demo'");
    expect(saved).not.toContain("/tmp/elsewhere");
    expect(saved).toContain("dataset_dir: '/app/data'");
  });

  it("places the user's datasets folder for <datasets>, quoting a path with spaces or quotes safely", () => {
    const p = { ...at, datasetsDir: "/Users/me/Library/Application Support/it's/datasets" };
    const yaml = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: support_chats");
    const { saved } = checkConfig(yaml, p);
    expect(saved).toContain("dataset_dir: '/Users/me/Library/Application Support/it''s/datasets'");
    expect(parseFlatYaml(saved!).entries.find((e) => e.key === "dataset_dir")?.value).toBe(p.datasetsDir);
  });

  it("takes LlamaFactory's DeepSpeed configs inside the image", () => {
    expect(codes(withLine("deepspeed: /app/examples/deepspeed/ds_z2_config.json"))).toEqual([]);
  });
});

describe("what is refused", () => {
  it("refuses anything but flat key: value lines", () => {
    expect(codes(withLine("lora_target:\n  - q_proj"))).toContain("nested");
    expect(codes(withLine("lora_target: [q_proj, v_proj]"))).toContain("nested");
    expect(codes(withLine("note: |\n  text"))).toContain("nested");
    expect(codes(withLine("model_name_or_path: Qwen/Qwen3-1.7B"))).toContain("duplicate");
    expect(codes(withLine("base: &b Qwen/Qwen3.5-0.8B"))).toContain("anchor");
    expect(codes(withLine("evil: !!python/object:os.system x"))).toContain("anchor");
    expect(codes(withLine('dataset_dir2: "\\x2fetc"'))).toContain("escape");
    expect(codes(withLine("not yaml at all"))).toContain("syntax");
    expect(codes(withLine("---\nsecond: doc"))).toContain("multi_doc");
  });

  it("refuses a dataset_dir that is neither of the workbench's folders, and the image's demos without Docker", () => {
    expect(codes(FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: /home/me/secrets"))).toContain("dataset_dir");
    expect(codes(FORM_YAML, { ...at, builtin: false })).toContain("builtin_needs_docker");
  });

  it("refuses a model that is not a Hugging Face id, and any other value that leaves the run", () => {
    expect(codes(FORM_YAML.replace("Qwen/Qwen3.5-0.8B", "/models/Qwen3.5-0.8B"))).toContain("model_id");
    expect(codes(FORM_YAML.replace("Qwen/Qwen3.5-0.8B", "../../etc/x"))).toContain("model_id");
    expect(codes(withLine("adapter_name_or_path: ../other-run"))).toContain("path_value");
    expect(codes(withLine("tokenized_path: /tmp/tok"))).toContain("path_value");
    expect(codes(withLine("cache_dir: ~/.cache"))).toContain("path_value");
    expect(codes(withLine("deepspeed: /etc/ds.json"))).toContain("path_value");
  });

  it("refuses a dataset the user's folder does not have, and a config missing what a run needs", () => {
    const mine = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: support_chats,nope");
    expect(checkConfig(mine, at).problems).toContainEqual(expect.objectContaining({ code: "unknown_dataset", value: "nope" }));
    expect(checkConfig(FORM_YAML.replace("template: qwen3_5\n", ""), at).problems).toContainEqual({ code: "missing", key: "template" });
    expect(codes(FORM_YAML.replace("do_train: true", "do_train: false"))).toContain("nothing_to_do");
  });
});

describe("a saved config back in the form", () => {
  it("drops output_dir and gives the dataset folders their form names again", () => {
    const { saved } = checkConfig(FORM_YAML, at);
    const form = toFormYaml(saved!, at.datasetsDir);
    expect(form).not.toContain("output_dir");
    expect(form).toContain("dataset_dir: <builtin>");
    expect(checkConfig(form, { ...at, run: "demo-2" }).saved).toContain("runs/demo-2'");
  });
});
