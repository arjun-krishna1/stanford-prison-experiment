// Reads prompts/ from disk once. The only file access in world, scheduler and prompts code;
// the engine (or the factory loader in src/sim) calls it at start.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { blockFiles, parsePromptData, YAML_FILES, type PromptData } from "./data.ts";

export const DEFAULT_PROMPTS_DIR = fileURLToPath(new URL("../../prompts/", import.meta.url));

export function readPromptFiles(promptsDir: string = DEFAULT_PROMPTS_DIR, version = 1): Map<string, string> {
  const files = new Map<string, string>();
  for (const rel of [...blockFiles(version), ...YAML_FILES]) files.set(rel, readFileSync(join(promptsDir, rel), "utf8"));
  return files;
}

export function loadPromptData(promptsDir: string = DEFAULT_PROMPTS_DIR, version = 1): PromptData {
  return parsePromptData(readPromptFiles(promptsDir, version), version);
}
