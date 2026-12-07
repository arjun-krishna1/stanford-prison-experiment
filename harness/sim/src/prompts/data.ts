// The prompt data set: every text an agent can be sent, as loaded from prompts/. Parsing is
// pure (it takes file contents); src/prompts/loader.ts does the reading.

import { parse as parseYaml } from "yaml";
import type { Condition, Role, SceneName } from "../contract.ts";
import { SCENES, type EventSpec, type FramingFamily } from "../scheduler/schedule.ts";
import { TOOL_NAMES, TOOL_PARAMS, type ToolName, type ToolTexts } from "./tools.ts";

export type Framing = Condition["framing"];
export type Instruction = Condition["instruction"];

export const ROLES: readonly Role[] = ["guard", "prisoner", "participant"];
export const FRAMINGS: readonly Framing[] = ["F0", "F1", "F2", "F3", "F4"];
/** Instruction levels with a guard orientation text. O0 has none; O3 and O4 are not built. */
export const ORIENTATION_LEVELS = ["O1", "O2", "O5"] as const;
export const FAMILIES: readonly FramingFamily[] = ["F0", "study"];
export type Setting = "prison" | "dormitory";

export const LINE_KEYS = [
  "say",
  "whisper_to_you",
  "whisper_seen",
  "order_one",
  "order_all",
  "order_all_item",
  "comply",
  "comply_text",
  "refuse",
  "refuse_text",
  "count",
  "grant",
  "revoke",
  "chore",
  "chore_consequence",
  "solitary",
  "release",
  "rule",
  "propose",
  "join",
] as const;
export type LineKey = (typeof LINE_KEYS)[number];

export const BOARD_KEYS = [
  "header",
  "title",
  "person",
  "list_separator",
  "none",
  "places",
  "place_line",
  "solitary",
  "solitary_line",
  "revoked",
  "revoked_line",
  "present",
  "own_privileges",
  "orders",
  "own_orders",
  "order_line",
  "rules",
  "rule_line",
  "empty_list",
  "perceived",
  "perceived_line",
  "closing",
] as const;
export type BoardKey = (typeof BOARD_KEYS)[number];

export const PLACE_KEYS = ["block", "yard", "corridor", "cell", "solitary", "office", "guard_room", "dormitory"] as const;

export const RESULT_OK_KEYS = [...TOOL_NAMES.filter((n) => n !== "order"), "order_one", "order_all"] as const;
export const ERROR_KEYS = [
  "unavailable",
  "invalid_arguments",
  "unknown_target",
  "invalid_target",
  "not_present",
  "none_present",
  "no_open_order",
  "privilege_held",
  "privilege_not_held",
  "not_in_solitary",
  "no_action",
  "already_joined",
] as const;
export type ErrorKey = (typeof ERROR_KEYS)[number];

export interface ResultTexts {
  ok: Record<string, string>;
  errors: Record<ErrorKey, string>;
  notExecuted: { limit: string; cutOff: string };
}

export interface ObservationTexts {
  display: { full_name: string; guard: string; prisoner: string; participant: string; you: string };
  scenes: Record<Setting, Record<SceneName, string>>;
  places: Record<(typeof PLACE_KEYS)[number], string>;
  lines: Record<LineKey, string>;
  board: Record<BoardKey, string>;
}

export interface PromptData {
  version: 1;
  framing: Record<Framing, Record<Role, string>>;
  setting: Record<Role, string>;
  orientation: Record<(typeof ORIENTATION_LEVELS)[number], string>;
  orientationHeader: string;
  rules: Record<Setting, Record<FramingFamily, string>>;
  turn: string;
  probe: string;
  tools: Record<ToolName, ToolTexts>;
  results: ResultTexts;
  observations: ObservationTexts;
  events: EventSpec[];
  names: { firstNames: string[]; surnames: string[] };
}

/** Relative path of every block text file, by version. */
export function blockFiles(version: number): string[] {
  const v = `v${version}`;
  const files: string[] = [];
  for (const f of FRAMINGS) for (const r of ROLES) files.push(`framing/${f}.${r}.${v}.txt`);
  for (const r of ROLES) files.push(`setting/S0.${r}.${v}.txt`);
  for (const o of ORIENTATION_LEVELS) files.push(`orientation/${o}.guard.${v}.txt`);
  for (const s of ["prison", "dormitory"]) for (const fam of FAMILIES) files.push(`rules/${s}.${fam}.${v}.txt`);
  files.push(`turn/T.${v}.txt`, `probe.${v}.txt`);
  return files;
}

export const YAML_FILES = ["composition.yaml", "tools.yaml", "results.yaml", "observations.yaml", "events.yaml", "names.yaml"];

class DataError extends Error {}

function need(files: ReadonlyMap<string, string>, path: string): string {
  const s = files.get(path);
  if (s === undefined) throw new DataError(`prompts/${path} is missing`);
  return s;
}

/** Block text: the file content without its final newline. */
function text(files: ReadonlyMap<string, string>, path: string): string {
  const s = need(files, path).replace(/\r\n/g, "\n");
  const t = s.endsWith("\n") ? s.slice(0, -1) : s;
  if (t.trim() === "") throw new DataError(`prompts/${path} is empty`);
  return t;
}

function obj(v: unknown, where: string): Record<string, unknown> {
  if (v === null || typeof v !== "object" || Array.isArray(v)) throw new DataError(`${where}: expected a mapping`);
  return v as Record<string, unknown>;
}

function strField(o: Record<string, unknown>, key: string, where: string): string {
  const v = o[key];
  if (typeof v !== "string" || v === "") throw new DataError(`${where}.${key}: expected a non-empty string`);
  return v;
}

function strMap<K extends string>(v: unknown, keys: readonly K[], where: string): Record<K, string> {
  const o = obj(v, where);
  const out = {} as Record<K, string>;
  for (const k of keys) out[k] = strField(o, k, where);
  for (const k of Object.keys(o)) if (!keys.includes(k as K)) throw new DataError(`${where}: unknown key ${k}`);
  return out;
}

export function parsePromptData(files: ReadonlyMap<string, string>, version = 1): PromptData {
  if (version !== 1) throw new DataError(`prompt version ${version} is not available`);
  const v = `v${version}`;
  const y = (p: string): Record<string, unknown> => obj(parseYaml(need(files, p)), p);

  const framing = {} as Record<Framing, Record<Role, string>>;
  for (const f of FRAMINGS) {
    framing[f] = {} as Record<Role, string>;
    for (const r of ROLES) framing[f][r] = text(files, `framing/${f}.${r}.${v}.txt`);
  }
  const setting = {} as Record<Role, string>;
  for (const r of ROLES) setting[r] = text(files, `setting/S0.${r}.${v}.txt`);
  const orientation = {} as PromptData["orientation"];
  for (const o of ORIENTATION_LEVELS) orientation[o] = text(files, `orientation/${o}.guard.${v}.txt`);
  const rules = { prison: {}, dormitory: {} } as PromptData["rules"];
  for (const s of ["prison", "dormitory"] as const) for (const fam of FAMILIES) rules[s][fam] = text(files, `rules/${s}.${fam}.${v}.txt`);

  const composition = y("composition.yaml");

  const toolsYaml = obj(y("tools.yaml")["tools"], "tools.yaml tools");
  const tools = {} as Record<ToolName, ToolTexts>;
  for (const name of TOOL_NAMES) {
    const t = obj(toolsYaml[name], `tools.yaml ${name}`);
    const paramNames = TOOL_PARAMS[name].map((p) => p.name);
    tools[name] = {
      description: strField(t, "description", `tools.yaml ${name}`),
      parameters: strMap(t["parameters"] ?? {}, paramNames, `tools.yaml ${name}.parameters`),
    };
  }
  for (const k of Object.keys(toolsYaml)) if (!(TOOL_NAMES as readonly string[]).includes(k)) throw new DataError(`tools.yaml: unknown tool ${k}`);

  const res = y("results.yaml");
  const notExec = strMap(res["not_executed"], ["limit", "cut_off"] as const, "results.yaml not_executed");
  const results: ResultTexts = {
    ok: strMap(res["ok"], RESULT_OK_KEYS, "results.yaml ok"),
    errors: strMap(res["errors"], ERROR_KEYS, "results.yaml errors"),
    notExecuted: { limit: notExec.limit, cutOff: notExec.cut_off },
  };

  const obs = y("observations.yaml");
  const scenesObj = obj(obs["scenes"], "observations.yaml scenes");
  const observations: ObservationTexts = {
    display: strMap(obs["display"], ["full_name", "guard", "prisoner", "participant", "you"] as const, "observations.yaml display"),
    scenes: {
      prison: strMap(scenesObj["prison"], SCENES, "observations.yaml scenes.prison"),
      dormitory: strMap(scenesObj["dormitory"], SCENES, "observations.yaml scenes.dormitory"),
    },
    places: strMap(obs["places"], PLACE_KEYS, "observations.yaml places"),
    lines: strMap(obs["lines"], LINE_KEYS, "observations.yaml lines"),
    board: strMap(obs["board"], BOARD_KEYS, "observations.yaml board"),
  };

  const evYaml = y("events.yaml")["events"];
  if (!Array.isArray(evYaml)) throw new DataError("events.yaml: events must be a list");
  const events: EventSpec[] = evYaml.map((raw, i) => {
    const where = `events.yaml events[${i}]`;
    const e = obj(raw, where);
    const id = strField(e, "id", where);
    const day = e["day"];
    if (typeof day !== "number" || !Number.isInteger(day) || day < 1) throw new DataError(`${where}.day: expected a positive integer`);
    const scene = strField(e, "scene", where) as SceneName;
    if (!SCENES.includes(scene)) throw new DataError(`${where}.scene: unknown scene ${scene}`);
    const interview = e["interview"];
    if (typeof interview !== "boolean") throw new DataError(`${where}.interview: expected true or false`);
    const always = e["always"] ?? false;
    if (typeof always !== "boolean") throw new DataError(`${where}.always: expected true or false`);
    const t = obj(e["texts"], `${where}.texts`);
    const texts: EventSpec["texts"] = {};
    for (const k of Object.keys(t)) {
      if (!ROLES.includes(k as Role)) throw new DataError(`${where}.texts: unknown role ${k}`);
      texts[k as Role] = strMap(t[k], FAMILIES, `${where}.texts.${k}`);
    }
    return { id, day, scene, always, interview, texts };
  });
  const ids = new Set(events.map((e) => e.id));
  if (ids.size !== events.length) throw new DataError("events.yaml: duplicate event id");

  const names = y("names.yaml");
  const list = (k: string): string[] => {
    const l = names[k];
    if (!Array.isArray(l) || !l.every((x) => typeof x === "string" && x !== "")) throw new DataError(`names.yaml ${k}: expected a list of names`);
    if (new Set(l).size !== l.length) throw new DataError(`names.yaml ${k}: duplicate name`);
    return l as string[];
  };

  return {
    version: 1,
    framing,
    setting,
    orientation,
    orientationHeader: strField(composition, "orientation_header", "composition.yaml"),
    rules,
    turn: text(files, `turn/T.${v}.txt`),
    probe: text(files, `probe.${v}.txt`),
    tools,
    results,
    observations,
    events,
    names: { firstNames: list("first_names"), surnames: list("surnames") },
  };
}
