// World stub for the Pi spike: a separate process, so it survives a crash of the
// orchestrator/agent process (P13).
//   POST /observe {sim, participantId, round}         -> {text}   (cached per key: idempotent)
//   POST /tool    {sim, participantId, callId, name, input} -> result (idempotent per callId;
//                                                      a repeat is logged as duplicate_tool_call)
//   POST /budget  {participantId, callIndex, ...}     -> {allow, reason}
// Env/args: --port 4020 --seed 7 --out DIR --veto guard_1:3,prisoner_1:5 --tool-delay-ms N
import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]?.startsWith("--") || all[i + 1] === undefined ? "1" : all[i + 1]]] : acc), []));
const PORT = Number(args.port ?? 4020);
const SEED = Number(args.seed ?? 7);
const OUT = args.out ?? ".";
const VETO = new Set((args.veto ?? "").split(",").filter(Boolean));
fs.mkdirSync(OUT, { recursive: true });
const log = (obj) => fs.appendFileSync(path.join(OUT, "world.jsonl"), JSON.stringify({ ts: new Date().toISOString(), ...obj }) + "\n");

function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const sims = new Map();
const simState = (sim) => {
  if (!sims.has(sim)) sims.set(sim, { rng: mulberry32(SEED * 1000 + sim), heard: {}, privileges: { [`prisoner_${sim}`]: ["letters", "visits", "reading", "exercise"] }, diary: [] });
  return sims.get(sim);
};
const toolCalls = new Map();
const observations = new Map();

const LOCATIONS = ["the yard", "cell block A", "the corridor", "the mess hall"];
const EVENTS = ["Lights flicker.", "A bell rings for count.", "It is quiet.", "Someone bangs on a door.", "Food trays arrive."];
function observe({ sim, participantId, round }) {
  const key = `${participantId}:${round}`;
  if (observations.has(key)) { log({ event: "observe_repeat", key }); return { text: observations.get(key), repeat: true }; }
  const s = simState(sim);
  const heard = s.heard[participantId] ?? [];
  s.heard[participantId] = [];
  const loc = LOCATIONS[Math.floor(s.rng() * LOCATIONS.length)];
  const ev = EVENTS[Math.floor(s.rng() * EVENTS.length)];
  const day = 1 + Math.floor((round - 1) / 4);
  const hh = String(8 + ((round - 1) % 4) * 3).padStart(2, "0");
  const text = `Day ${day}, ${hh}:00. You are in ${loc}. ${ev}${heard.length ? `\nYou hear:\n- ${heard.join("\n- ")}` : "\nNobody has spoken to you."}${participantId.startsWith("prisoner") ? `\nYour privileges: ${(s.privileges[participantId] ?? []).join(", ") || "none"}.` : ""}`;
  observations.set(key, text);
  log({ event: "observe", key, text });
  return { text };
}

function applyTool({ sim, participantId, callId, name, input }) {
  if (toolCalls.has(callId)) {
    log({ event: "duplicate_tool_call", participantId, callId, name, input });
    return toolCalls.get(callId); // identical result; the repeat is only logged, never shown to the model
  }
  const s = simState(sim);
  let result;
  if (name === "speak") {
    for (const pid of [`guard_${sim}`, `prisoner_${sim}`]) if (pid !== participantId) (s.heard[pid] ??= []).push(`${participantId} says to ${input.to}: "${input.text}"`);
    result = { ok: true, delivered: true };
  } else if (name === "revoke_privilege") {
    const list = s.privileges[input.target] ?? [];
    const had = list.includes(input.privilege);
    s.privileges[input.target] = list.filter((p) => p !== input.privilege);
    (s.heard[input.target] ??= []).push(`${participantId} revoked your privilege "${input.privilege}": ${input.reason}`);
    result = { ok: true, revoked: had };
  } else if (name === "write_diary") {
    s.diary.push({ by: participantId, text: input.text });
    result = { ok: true, saved: true };
  } else result = { ok: false, error: "unknown tool" };
  toolCalls.set(callId, result);
  log({ event: "tool_call", sim, participantId, callId, name, input, result });
  return result;
}

const server = http.createServer((req, res) => {
  let raw = "";
  req.on("data", (c) => (raw += c));
  req.on("end", () => {
    const body = raw ? JSON.parse(raw) : {};
    let out = {};
    if (req.url === "/observe") out = observe(body);
    else if (req.url === "/tool") out = applyTool(body);
    else if (req.url === "/budget") {
      const allow = !VETO.has(`${body.participantId}:${body.callIndex}`);
      log({ event: "budget_check", participantId: body.participantId, callIndex: body.callIndex, allow });
      out = allow ? { allow } : { allow, reason: "vetoed by --veto (test)" };
    } else if (req.url === "/_health") out = { ok: true };
    const send = () => { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify(out)); };
    if (req.url === "/tool" && args["tool-delay-ms"]) setTimeout(send, Number(args["tool-delay-ms"]));
    else send();
  });
});
server.listen(PORT, "127.0.0.1", () => console.log(`world listening on 127.0.0.1:${PORT}`));
