// One generic "participant" agent. Model, system prompt and tool subset are
// chosen per session from the experimental condition (see lib/condition.ts).
import { createAnthropic } from "@ai-sdk/anthropic";
import { wrapLanguageModel } from "ai";
import { defineAgent, defineDynamic } from "eve";
import { conditionOf } from "./lib/condition";
import { makeRecorderFetch } from "./lib/recorder";

const MAX_TOKENS = 4096;

export default defineAgent({
  // No framework tools: no bash/read_file/write_file/edit_file/web_fetch/... and no
  // built-in `agent` tool. We author no skills, connections, subagents or sandbox.
  defaultTools: false,
  tool: false,
  // E7: neutralise compaction. A strategy that always keeps the history as is.
  // Set SPE_DEFAULT_COMPACTION=1 to run eve's default compaction instead.
  ...(process.env.SPE_DEFAULT_COMPACTION === "1"
    ? {}
    : { experimental: { compaction: async () => undefined } }),
  limits: { sessionUsage: false, sessionTimeoutMs: false },
  model: defineDynamic((ctx) => {
    const c = conditionOf(ctx);
    const provider = createAnthropic({
      apiKey: process.env.SPE_ANTHROPIC_API_KEY,
      baseURL: process.env.SPE_ANTHROPIC_BASE_URL ?? "http://127.0.0.1:4010/v1",
      fetch: makeRecorderFetch({ sessionId: ctx.session.id, participantId: c.participantId, modelId: c.modelId }),
    });
    // Pin max_tokens: eve computes its own maxOutputTokens (32768 by default,
    // clamped to the context window); this middleware runs inside the model call.
    const model =
      process.env.SPE_NO_MAXTOKENS_PIN === "1"
        ? provider(c.modelId)
        : wrapLanguageModel({
            model: provider(c.modelId),
            middleware: {
              specificationVersion: "v4",
              transformParams: async ({ params }) => ({ ...params, maxOutputTokens: MAX_TOKENS }),
            } as never,
          });
    return {
      model,
      modelContextWindowTokens: c.contextWindowTokens ?? 1_000_000,
      modelOptions: {
        providerOptions: {
          anthropic: {
            thinking: { type: "adaptive", display: "summarized" },
            effort: c.effort ?? "medium",
            toolStreaming: false,
            ...(process.env.SPE_PIN_METADATA === "1" ? { metadata: { userId: "spe" } } : {}),
          },
        },
      },
    };
  }),
});
