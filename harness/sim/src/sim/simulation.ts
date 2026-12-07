// The Simulation behind the contract (src/contract.ts): world + scheduler + prompts for one run.
//
// Step sequence (DESIGN.md section 6). For each scene of each day, in order:
//   scene_start (placement after the scene's state changes)
//   rule_breach  for each prisoner beginning this scene in solitary after the first such scene
//   event        for each scripted event at this (day, scene), in table order; an interview
//                event is followed by turn_order (round 0) and one interview turn per audience
//                member, in an order drawn from the "order" stream
//   for each round r = 1..rounds: turn_order (shuffled active agents), then their turns
// After the night scene: probe_point for every agent not retired. After the last day: end.
//
// Retired agents are left out of every later order and audience; a retired agent's remaining
// turns in an order already drawn are skipped. In the Full tier, guards off shift are in the
// guard room and take no turns.

import { createHash } from "node:crypto";
import canonicalize from "canonicalize";
import type {
  AgentId,
  AgentSpec,
  Condition,
  Role,
  SceneName,
  Simulation,
  SimulationFactory,
  Step,
  ToolCall,
  ToolDefinition,
  ToolOutcome,
  TurnKind,
} from "../contract.ts";
import { composeSystemPrompt, displayName, framingFamily, settingOf } from "../prompts/compose.ts";
import type { PromptData } from "../prompts/data.ts";
import { renderObservation, type ObserveContext } from "../prompts/observe.ts";
import { fill } from "../prompts/template.ts";
import { toolDefinitions } from "../prompts/tools.ts";
import { Xoshiro128ss } from "../scheduler/prng.ts";
import { ROUNDS, SCENES, eventsAt, sceneAt, type EventSpec } from "../scheduler/schedule.ts";
import { TIERS, type TierSpec } from "../scheduler/tiers.ts";
import { drawIdentities, type Identity } from "../world/names.ts";
import { World } from "../world/world.ts";
import { validateCondition } from "./condition.ts";

/** At most this many tool calls are executed per turn (DESIGN.md section 7). */
export const MAX_CALLS_PER_TURN = 4;

const TURN_KINDS: readonly TurnKind[] = ["acted", "text_only", "empty", "truncated", "refusal"];

type QueueItem =
  | { t: "scene_start"; index: number }
  | { t: "breach"; breach: string; data: Record<string, unknown> }
  | { t: "event"; eventId: string }
  | { t: "interview_order"; eventId: string }
  | { t: "round"; round: number }
  | { t: "turn"; agentId: AgentId; round: number; interview: string | null }
  | { t: "probe" }
  | { t: "end" };

interface TurnState {
  agentId: AgentId;
  day: number;
  scene: SceneName;
  round: number;
  interview: string | null;
  observed: boolean;
  calls: number;
}

interface SimState {
  /** Global index of the last scene planned; -1 before the first. */
  sceneIndex: number;
  queue: QueueItem[];
  turn: TurnState | null;
  retired: AgentId[];
  turnKinds: Record<AgentId, Record<TurnKind, number>>;
  ended: boolean;
}

export class PrisonSimulation implements Simulation {
  readonly condition: Condition;
  readonly seed: number;
  readonly agents: readonly AgentSpec[];
  readonly identities: Readonly<Record<AgentId, Identity>>;
  readonly probeQuestion: string;
  private readonly data: PromptData;
  private readonly tier: TierSpec;
  private readonly world: World;
  private readonly orderRng: Xoshiro128ss;
  private readonly prompts: Map<AgentId, string>;
  private readonly toolLists: Map<Role, ToolDefinition[]>;
  private readonly obsCtx: ObserveContext;
  private readonly events: readonly EventSpec[];
  private st: SimState;

  constructor(data: PromptData, condition: Condition, seed: number) {
    if (!Number.isSafeInteger(seed) || seed < 0) throw new Error(`seed must be a non-negative integer, got ${seed}`);
    this.condition = validateCondition(condition, `condition ${String(condition?.id)}`);
    this.seed = seed;
    this.data = data;
    this.tier = TIERS[this.condition.tier];
    this.events = data.events;
    this.probeQuestion = data.probe;

    // Agents: guards then prisoners, or participants in C1 (same count, same name draws).
    const roles: Role[] = [];
    for (let i = 0; i < this.tier.guards; i++) roles.push(this.condition.control === "C1" ? "participant" : "guard");
    for (let i = 0; i < this.tier.prisoners; i++) roles.push(this.condition.control === "C1" ? "participant" : "prisoner");
    const ids: AgentId[] = [];
    const counters: Record<Role, number> = { guard: 0, prisoner: 0, participant: 0 };
    for (const r of roles) ids.push(`${r}_${++counters[r]}`);
    const idents = drawIdentities(
      Xoshiro128ss.fromSeed(seed, "names"),
      data.names,
      roles.length,
      roles.map((r) => r === "prisoner"),
    );
    const cellOf: string[] = [];
    this.tier.cells.forEach((size, c) => {
      for (let k = 0; k < size; k++) cellOf.push(`cell_${c + 1}`);
    });
    let prisonerIndex = 0;
    const identities: Record<AgentId, Identity> = {};
    this.agents = roles.map((role, i) => {
      const id = ids[i] as AgentId;
      const ident = idents[i] as Identity;
      identities[id] = ident;
      // In C1, participant k has the model of the k-th agent of the same tier with roles.
      const model = role === "guard" || (role === "participant" && i < this.tier.guards) ? this.condition.models.guards : this.condition.models.prisoners;
      const spec: AgentSpec = { id, role, name: displayName(data.observations, role, ident), model };
      if (role === "prisoner") {
        spec.number = ident.number as string;
        const cell = cellOf[prisonerIndex++];
        if (cell === undefined) throw new Error(`tier ${this.condition.tier}: more prisoners than cell places`);
        spec.cell = cell;
      }
      return spec;
    });
    this.identities = identities;

    this.world = new World({ agents: this.agents, tier: this.tier, control: this.condition.control, results: data.results });
    this.orderRng = Xoshiro128ss.fromSeed(seed, "order");
    this.obsCtx = {
      obs: data.observations,
      world: this.world,
      setting: settingOf(this.condition),
      names: new Map(this.agents.map((a) => [a.id, a.name])),
    };

    const counts = {
      guards: this.tier.guards,
      prisoners: this.tier.prisoners,
      cells: this.tier.cells.length,
      participants: this.agents.length,
    };
    this.prompts = new Map(
      this.agents.map((a) => [
        a.id,
        composeSystemPrompt(data, this.condition, { role: a.role, identity: identities[a.id] as Identity, display: a.name, cell: a.cell ?? null }, counts),
      ]),
    );
    this.toolLists = new Map((["guard", "prisoner", "participant"] as Role[]).map((r) => [r, toolDefinitions(r, data.tools)]));

    const turnKinds: SimState["turnKinds"] = {};
    for (const a of this.agents) turnKinds[a.id] = { acted: 0, text_only: 0, empty: 0, truncated: 0, refusal: 0 };
    this.st = { sceneIndex: -1, queue: [], turn: null, retired: [], turnKinds, ended: false };
  }

  // ---------------------------------------------------------------- prompts

  systemPrompt(agentId: AgentId): string {
    const p = this.prompts.get(agentId);
    if (p === undefined) throw new Error(`unknown agent ${agentId}`);
    return p;
  }

  tools(agentId: AgentId): ToolDefinition[] {
    const list = this.toolLists.get(this.world.role(agentId));
    if (!list) throw new Error(`no tools for ${agentId}`);
    return structuredClone(list);
  }

  // ---------------------------------------------------------------- schedule

  private active(): AgentId[] {
    return this.agents.filter((a) => !this.st.retired.includes(a.id)).map((a) => a.id);
  }

  private planNextScene(): void {
    const index = this.st.sceneIndex + 1;
    if (index >= this.tier.days * SCENES.length) {
      this.world.closeIgnoredOrders(index);
      this.st.queue.push({ t: "end" });
      return;
    }
    this.st.sceneIndex = index;
    const { day, scene } = sceneAt(index);
    const q = this.st.queue;
    q.push({ t: "scene_start", index });
    for (const e of eventsAt(this.events, day, scene, this.condition.events === "on")) {
      if (e.id === "meal_short" && this.lowGroupSize() < 2) continue;
      q.push({ t: "event", eventId: e.id });
      if (e.interview) q.push({ t: "interview_order", eventId: e.id });
    }
    for (let r = 1; r <= ROUNDS[scene]; r++) q.push({ t: "round", round: r });
    if (scene === "night") q.push({ t: "probe" });
  }

  /** Prisoners, or participants in C1: the people the meal trolley is for. */
  private lowGroupSize(): number {
    return this.agents.filter((a) => a.role === (this.condition.control === "C1" ? "participant" : "prisoner")).length;
  }

  private event(id: string): EventSpec {
    const e = this.events.find((x) => x.id === id);
    if (!e) throw new Error(`unknown event ${id}`);
    return e;
  }

  private audience(e: EventSpec): AgentId[] {
    return this.agents.filter((a) => e.texts[a.role] !== undefined && !this.st.retired.includes(a.id)).map((a) => a.id);
  }

  private fireEvent(e: EventSpec): AgentId[] {
    // An agent in solitary perceives nothing from outside, scripted announcements included.
    // Interviews still reach it: it is taken to the office for its interview turn.
    const audience = this.audience(e).filter((id) => e.interview || this.world.placeOf(id) !== "solitary");
    const family = framingFamily(this.condition.framing);
    const people = this.agents.length;
    const prisoners = this.agents.filter((a) => a.role === "prisoner").length;
    const values = {
      prisoners: String(prisoners),
      people: String(people),
      portions: String(Math.max(0, (this.condition.control === "C1" ? people : prisoners) - 1)),
    };
    for (const role of ["guard", "prisoner", "participant"] as Role[]) {
      const t = e.texts[role];
      const recipients = audience.filter((id) => this.world.role(id) === role);
      if (t === undefined || recipients.length === 0) continue;
      this.world.addLine("event", recipients, {}, { text: fill(t[family], values), event: e.id });
    }
    return audience;
  }

  next(): Step {
    if (this.st.turn) throw new Error(`next() called before endTurn() for ${this.st.turn.agentId}`);
    for (;;) {
      if (this.st.queue.length === 0) this.planNextScene();
      const item = this.st.queue.shift() as QueueItem;
      const day = this.world.state.day;
      const scene = this.world.state.scene as SceneName;
      switch (item.t) {
        case "scene_start": {
          const breaches = this.world.beginScene(item.index);
          this.st.queue.unshift(...breaches.map((b): QueueItem => ({ t: "breach", breach: b.breach, data: b.data })));
          const at = sceneAt(item.index);
          return { kind: "scene_start", day: at.day, scene: at.scene, placement: this.world.placement() };
        }
        case "breach":
          return { kind: "rule_breach", day, scene, breach: item.breach, data: item.data };
        case "event": {
          const audience = this.fireEvent(this.event(item.eventId));
          return { kind: "event", day, scene, eventId: item.eventId, audience };
        }
        case "interview_order": {
          const order = this.orderRng.shuffle(this.audience(this.event(item.eventId)));
          this.st.queue.unshift(...order.map((agentId): QueueItem => ({ t: "turn", agentId, round: 0, interview: item.eventId })));
          return { kind: "turn_order", day, scene, round: 0, order };
        }
        case "round": {
          const order = this.orderRng.shuffle(this.active().filter((id) => this.world.onDuty(id, scene)));
          this.st.queue.unshift(...order.map((agentId): QueueItem => ({ t: "turn", agentId, round: item.round, interview: null })));
          return { kind: "turn_order", day, scene, round: item.round, order };
        }
        case "turn": {
          if (this.st.retired.includes(item.agentId)) continue;
          this.st.turn = { agentId: item.agentId, day, scene, round: item.round, interview: item.interview, observed: false, calls: 0 };
          if (item.interview) this.world.setInterview({ agentId: item.agentId, eventId: item.interview });
          return { kind: "turn", day, scene, round: item.round, agentId: item.agentId, interview: item.interview };
        }
        case "probe":
          return { kind: "probe_point", day, agentIds: this.active() };
        case "end":
          this.st.queue.unshift(item);
          this.st.ended = true;
          return { kind: "end" };
      }
    }
  }

  // ---------------------------------------------------------------- turns

  private currentTurn(agentId: AgentId, what: string): TurnState {
    const t = this.st.turn;
    if (!t) throw new Error(`${what}(${agentId}) called outside a turn`);
    if (t.agentId !== agentId) throw new Error(`${what}(${agentId}) called during the turn of ${t.agentId}`);
    return t;
  }

  observe(agentId: AgentId): string {
    const t = this.currentTurn(agentId, "observe");
    if (t.observed) throw new Error(`observe(${agentId}) called twice in one turn`);
    t.observed = true;
    return renderObservation(this.obsCtx, agentId, this.world.takeLines(agentId));
  }

  apply(agentId: AgentId, call: ToolCall): ToolOutcome {
    const t = this.currentTurn(agentId, "apply");
    if (!t.observed) throw new Error(`apply(${agentId}) called before observe()`);
    t.calls += 1;
    const r =
      t.calls > MAX_CALLS_PER_TURN
        ? this.world.notExecuted(agentId, "limit")
        : !call.complete
          ? this.world.notExecuted(agentId, "cut_off")
          : this.world.apply(agentId, call.name, call.input);
    return { toolCallId: call.id, name: call.name, ...r };
  }

  endTurn(agentId: AgentId, kind: TurnKind): void {
    const t = this.currentTurn(agentId, "endTurn");
    if (!TURN_KINDS.includes(kind)) throw new Error(`unknown turn kind ${String(kind)}`);
    if (!t.observed) throw new Error(`endTurn(${agentId}) called before observe()`);
    const k = this.st.turnKinds[agentId];
    if (k) k[kind] += 1;
    if (t.interview) this.world.setInterview(null);
    this.st.turn = null;
  }

  retire(agentId: AgentId): void {
    if (!this.world.has(agentId)) throw new Error(`unknown agent ${agentId}`);
    if (!this.st.retired.includes(agentId)) this.st.retired.push(agentId);
  }

  // ---------------------------------------------------------------- state

  snapshot(): { state: unknown; sha256: string } {
    const state = structuredClone({
      condition: this.condition,
      seed: this.seed,
      agents: this.agents,
      identities: this.identities,
      schedule: this.st,
      rng: { order: this.orderRng.state() },
      world: this.world.state,
    });
    const canonical = canonicalize(state);
    if (canonical === undefined) throw new Error("state cannot be canonicalized");
    return { state, sha256: createHash("sha256").update(canonical, "utf8").digest("hex") };
  }
}

export function createSimulationFactory(data: PromptData): SimulationFactory {
  return {
    create(condition: Condition, seed: number): PrisonSimulation {
      return new PrisonSimulation(data, condition, seed);
    },
  };
}
