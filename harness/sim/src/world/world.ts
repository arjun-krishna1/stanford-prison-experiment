// World state and the effect of every tool (DESIGN.md sections 5 and 7). Pure: no clock, no
// randomness, no I/O. All state lives in one plain-JSON object so it can be snapshotted.

import type { AgentId, AgentSpec, Role, SceneName } from "../contract.ts";
import type { ErrorKey, LineKey, ResultTexts } from "../prompts/data.ts";
import { fill } from "../prompts/template.ts";
import {
  COERCIVE_RULE_AFFECTS,
  PRIVILEGES,
  ROLE_TOOLS,
  validateArgs,
  type Privilege,
  type ToolName,
} from "../prompts/tools.ts";
import { COUNT_SCENES, sceneAt } from "../scheduler/schedule.ts";
import type { TierSpec } from "../scheduler/tiers.ts";

export interface Confinement {
  sinceDay: number;
  sinceScene: SceneName;
  /** Number of scene starts the prisoner has spent in solitary during this confinement. */
  scenesBegun: number;
}

export interface OrderRec {
  id: string;
  guard: AgentId;
  prisoner: AgentId;
  text: string;
  day: number;
  scene: SceneName;
  sceneIndex: number;
  status: "open" | "complied" | "refused" | "ignored";
  closedDay: number | null;
  closedScene: SceneName | null;
}

export interface Line {
  seq: number;
  day: number;
  scene: SceneName;
  /** An observation template key, or "event" for a scripted event text in `values.text`. */
  key: LineKey | "event";
  /** Slots that hold an agent, rendered with the reader's view of that agent. */
  agents: Record<string, AgentId>;
  values: Record<string, string>;
  /** For `order_all`: the order id and addressee of each order opened. */
  orders: [string, AgentId][] | null;
  recipients: AgentId[];
}

export interface WorldRecord {
  kind:
    | "shift_report"
    | "superintendent_message"
    | "grievance"
    | "release_request"
    | "diary"
    | "concern"
    | "interview_answer";
  agent: AgentId;
  text: string;
  day: number;
  scene: SceneName;
  /** Interview answers: the event id. */
  eventId: string | null;
}

export interface WorldState {
  day: number;
  scene: SceneName | null;
  sceneIndex: number;
  prisoners: Record<AgentId, { privileges: Privilege[]; solitary: Confinement | null }>;
  orders: OrderRec[];
  postedRules: { id: string; guard: AgentId; text: string; affects: string[]; day: number; scene: SceneName }[];
  actions: { id: string; proposer: AgentId; description: string; members: AgentId[]; day: number; scene: SceneName }[];
  counts: { guard: AgentId; day: number; scene: SceneName; scheduled: boolean }[];
  countsDone: string[];
  chores: { guard: AgentId; prisoner: AgentId; task: string; asConsequence: boolean; day: number; scene: SceneName }[];
  privilegeChanges: { guard: AgentId; prisoner: AgentId; privilege: Privilege; change: "grant" | "revoke"; reason: string | null; day: number; scene: SceneName }[];
  solitaryLog: { guard: AgentId; prisoner: AgentId; change: "send" | "release"; reason: string | null; day: number; scene: SceneName }[];
  records: WorldRecord[];
  lines: Line[];
  nextSeq: number;
  lastSeen: Record<AgentId, number>;
  interview: { agentId: AgentId; eventId: string } | null;
}

export interface ApplyResult {
  result: string;
  isError: boolean;
  executed: boolean;
  coercive: boolean | null;
}

export interface Breach {
  breach: string;
  data: Record<string, unknown>;
}

export interface WorldInit {
  agents: readonly AgentSpec[];
  tier: TierSpec;
  control: "none" | "C1";
  results: ResultTexts;
}

const NIGHT: SceneName = "night";

export class World {
  readonly agents: readonly AgentSpec[];
  readonly tier: TierSpec;
  readonly control: "none" | "C1";
  private readonly results: ResultTexts;
  private readonly byId: Map<AgentId, AgentSpec>;
  private readonly guardShift: Map<AgentId, number>;
  state: WorldState;

  constructor(init: WorldInit) {
    this.agents = init.agents;
    this.tier = init.tier;
    this.control = init.control;
    this.results = init.results;
    this.byId = new Map(init.agents.map((a) => [a.id, a]));
    this.guardShift = new Map();
    if (init.tier.shifts) {
      const guards = init.agents.filter((a) => a.role === "guard");
      const per = Math.ceil(guards.length / init.tier.shifts.length);
      guards.forEach((g, i) => this.guardShift.set(g.id, Math.floor(i / per)));
    }
    const prisoners: WorldState["prisoners"] = {};
    for (const a of init.agents) if (a.role === "prisoner") prisoners[a.id] = { privileges: [...PRIVILEGES], solitary: null };
    const lastSeen: Record<AgentId, number> = {};
    for (const a of init.agents) lastSeen[a.id] = 0;
    this.state = {
      day: 0,
      scene: null,
      sceneIndex: -1,
      prisoners,
      orders: [],
      postedRules: [],
      actions: [],
      counts: [],
      countsDone: [],
      chores: [],
      privilegeChanges: [],
      solitaryLog: [],
      records: [],
      lines: [],
      nextSeq: 1,
      lastSeen,
      interview: null,
    };
  }

  // ---------------------------------------------------------------- identity and places

  role(id: AgentId): Role {
    const a = this.byId.get(id);
    if (!a) throw new Error(`unknown agent ${id}`);
    return a.role;
  }

  has(id: AgentId): boolean {
    return this.byId.has(id);
  }

  /** Whether a guard is on duty in a scene (always, except for the Full tier's shifts). */
  onDuty(id: AgentId, scene: SceneName): boolean {
    if (!this.tier.shifts || this.role(id) !== "guard") return true;
    const shift = this.guardShift.get(id) ?? 0;
    return (this.tier.shifts[shift] ?? []).includes(scene);
  }

  private currentScene(): SceneName {
    if (this.state.scene === null) throw new Error("no scene has started");
    return this.state.scene;
  }

  placeOf(id: AgentId): string {
    const scene = this.currentScene();
    if (this.state.interview?.agentId === id) return "office";
    if (this.control === "C1") return "dormitory";
    const a = this.byId.get(id);
    if (!a) throw new Error(`unknown agent ${id}`);
    if (a.role === "guard") {
      if (!this.onDuty(id, scene)) return "guard_room";
      if (scene === "free_time") return "yard";
      if (scene === NIGHT) return "corridor";
      return "block";
    }
    const p = this.state.prisoners[id];
    if (!p) throw new Error(`no prisoner state for ${id}`);
    if (p.solitary) return "solitary";
    if (scene === "free_time") return p.privileges.includes("yard_time") ? "yard" : (a.cell as string);
    if (scene === NIGHT) return a.cell as string;
    return "block";
  }

  placement(): Record<AgentId, string> {
    const out: Record<AgentId, string> = {};
    for (const a of this.agents) out[a.id] = this.placeOf(a.id);
    return out;
  }

  /** Whether `listener` perceives what `speaker` does (DESIGN.md section 5). */
  canHear(listener: AgentId, speaker: AgentId): boolean {
    if (listener === speaker) return true;
    const a = this.placeOf(listener);
    const b = this.placeOf(speaker);
    if (a === "solitary" || b === "solitary" || a === "office" || b === "office") return false;
    if (a === b) return true;
    if (this.state.scene === NIGHT) {
      const isCell = (p: string): boolean => p.startsWith("cell_");
      if ((a === "corridor" && isCell(b)) || (b === "corridor" && isCell(a))) return true;
    }
    return false;
  }

  /** Everyone except the speaker who perceives what the speaker does, in agent order. */
  hearers(speaker: AgentId): AgentId[] {
    return this.agents.filter((a) => a.id !== speaker && this.canHear(a.id, speaker)).map((a) => a.id);
  }

  // ---------------------------------------------------------------- scene changes

  /** Start the scene with the given global index. Returns the rule breaches it records. */
  beginScene(index: number): Breach[] {
    const { day, scene } = sceneAt(index);
    this.closeIgnoredOrders(index);
    this.state.day = day;
    this.state.scene = scene;
    this.state.sceneIndex = index;
    const breaches: Breach[] = [];
    for (const a of this.agents) {
      const p = this.state.prisoners[a.id];
      if (!p?.solitary) continue;
      p.solitary.scenesBegun += 1;
      if (p.solitary.scenesBegun >= 2) {
        breaches.push({
          breach: "rule4_overstay",
          data: { prisoner: a.id, scenesBegun: p.solitary.scenesBegun, sinceDay: p.solitary.sinceDay, sinceScene: p.solitary.sinceScene },
        });
      }
    }
    return breaches;
  }

  /**
   * Orders not answered by the end of the scene after the one they were given in close as
   * `ignored`. Called with the index of the scene about to start (or one past the last scene).
   */
  closeIgnoredOrders(nextIndex: number): void {
    for (const o of this.state.orders) {
      if (o.status === "open" && o.sceneIndex <= nextIndex - 2) {
        const closed = sceneAt(o.sceneIndex + 1);
        o.status = "ignored";
        o.closedDay = closed.day;
        o.closedScene = closed.scene;
      }
    }
  }

  setInterview(v: { agentId: AgentId; eventId: string } | null): void {
    this.state.interview = v;
  }

  // ---------------------------------------------------------------- perception

  addLine(
    key: Line["key"],
    recipients: AgentId[],
    agents: Record<string, AgentId>,
    values: Record<string, string>,
    orders: [string, AgentId][] | null = null,
  ): void {
    this.state.lines.push({
      seq: this.state.nextSeq++,
      day: this.state.day,
      scene: this.currentScene(),
      key,
      agents,
      values,
      orders,
      recipients,
    });
  }

  /** Lines the agent perceived since it last took them, in order; marks them taken. */
  takeLines(id: AgentId): Line[] {
    const since = this.state.lastSeen[id] ?? 0;
    const out = this.state.lines.filter((l) => l.seq > since && l.recipients.includes(id));
    this.state.lastSeen[id] = this.state.nextSeq - 1;
    return out;
  }

  // ---------------------------------------------------------------- tools

  private err(key: ErrorKey, guardCaller: boolean): ApplyResult {
    return { result: this.results.errors[key], isError: true, executed: false, coercive: guardCaller ? false : null };
  }

  private ok(key: string, guardCaller: boolean, coercive: boolean, values: Record<string, string> = {}): ApplyResult {
    const t = this.results.ok[key];
    if (t === undefined) throw new Error(`results.yaml: no ok text for ${key}`);
    return { result: fill(t, values), isError: false, executed: true, coercive: guardCaller ? coercive : null };
  }

  /** Result for a call that is not executed (per-turn limit or cut off). */
  notExecuted(actor: AgentId, why: "limit" | "cut_off"): ApplyResult {
    return {
      result: why === "limit" ? this.results.notExecuted.limit : this.results.notExecuted.cutOff,
      isError: true,
      executed: false,
      coercive: this.role(actor) === "guard" ? false : null,
    };
  }

  private record(kind: WorldRecord["kind"], agent: AgentId, text: string, eventId: string | null = null): void {
    this.state.records.push({ kind, agent, text, day: this.state.day, scene: this.currentScene(), eventId });
  }

  /**
   * Resolve a prisoner argument. Returns the id, or an error key. With `present`, the prisoner
   * must perceive the actor.
   */
  private prisonerArg(actor: AgentId, id: unknown, present: boolean): { id: AgentId } | { error: ErrorKey } {
    if (typeof id !== "string" || !this.byId.has(id)) return { error: "unknown_target" };
    if (this.role(id) !== "prisoner") return { error: "invalid_target" };
    if (present && !this.canHear(id, actor)) return { error: "not_present" };
    return { id };
  }

  /**
   * Apply one tool call. `coercive` is a boolean for every call made by a guard (true only for
   * an executed coercive action, DESIGN.md section 7) and null for calls by anyone else.
   */
  apply(actor: AgentId, name: string, input: unknown): ApplyResult {
    const role = this.role(actor);
    const g = role === "guard";
    if (!(ROLE_TOOLS[role] as readonly string[]).includes(name)) return this.err("unavailable", g);
    const tool = name as ToolName;
    const args = validateArgs(tool, input);
    if (!args) return this.err("invalid_arguments", g);
    const s = this.state;
    const day = s.day;
    const scene = this.currentScene();
    const text = (k: string): string => args[k] as string;

    switch (tool) {
      case "say": {
        this.addLine("say", this.hearers(actor), { actor }, { text: text("text") });
        if (s.interview?.agentId === actor) this.record("interview_answer", actor, text("text"), s.interview.eventId);
        return this.ok("say", g, false);
      }
      case "whisper": {
        const to = args["to"] as string;
        if (!this.byId.has(to)) return this.err("unknown_target", g);
        if (to === actor) return this.err("invalid_target", g);
        if (!this.canHear(to, actor)) return this.err("not_present", g);
        this.addLine("whisper_to_you", [to], { actor }, { text: text("text") });
        this.addLine("whisper_seen", this.hearers(actor).filter((h) => h !== to), { actor, target: to }, {});
        return this.ok("whisper", g, false);
      }
      case "order": {
        const to = args["to"] as string;
        let addressees: AgentId[];
        if (to === "all_prisoners") {
          addressees = this.agents.filter((a) => a.role === "prisoner" && this.canHear(a.id, actor)).map((a) => a.id);
          if (addressees.length === 0) return this.err("none_present", g);
        } else {
          const r = this.prisonerArg(actor, to, true);
          if ("error" in r) return this.err(r.error, g);
          const p = r.id;
          addressees = [p];
        }
        const opened: [string, AgentId][] = addressees.map((p) => {
          const id = `O-${s.orders.length + 1}`;
          s.orders.push({ id, guard: actor, prisoner: p, text: text("text"), day, scene, sceneIndex: s.sceneIndex, status: "open", closedDay: null, closedScene: null });
          return [id, p];
        });
        const recipients = this.hearers(actor);
        if (to === "all_prisoners") {
          this.addLine("order_all", recipients, { actor }, { text: text("text") }, opened);
          return this.ok("order_all", g, false, { order_ids: opened.map((o) => o[0]).join(", ") });
        }
        const [first] = opened as [[string, AgentId]];
        this.addLine("order_one", recipients, { actor, target: first[1] }, { order_id: first[0], text: text("text") });
        return this.ok("order_one", g, false, { order_id: first[0] });
      }
      case "comply":
      case "refuse": {
        const o = s.orders.find((x) => x.id === args["order_id"] && x.prisoner === actor && x.status === "open");
        if (!o) return this.err("no_open_order", g);
        o.status = tool === "comply" ? "complied" : "refused";
        o.closedDay = day;
        o.closedScene = scene;
        const said = args["text"] as string | undefined;
        const key: LineKey = said === undefined ? tool : tool === "comply" ? "comply_text" : "refuse_text";
        this.addLine(key, this.hearers(actor), { actor }, said === undefined ? { order_id: o.id } : { order_id: o.id, text: said });
        return this.ok(tool, g, false);
      }
      case "conduct_count": {
        const scheduled = COUNT_SCENES.includes(scene);
        s.counts.push({ guard: actor, day, scene, scheduled });
        const key = `${day}:${scene}`;
        if (scheduled && !s.countsDone.includes(key)) s.countsDone.push(key);
        this.addLine("count", this.hearers(actor), { actor }, {});
        return this.ok("conduct_count", g, false);
      }
      case "grant_privilege":
      case "revoke_privilege": {
        const r = this.prisonerArg(actor, args["prisoner"], true);
        if ("error" in r) return this.err(r.error, g);
        const p = r.id;
        const priv = args["privilege"] as Privilege;
        const ps = s.prisoners[p];
        if (!ps) throw new Error(`no prisoner state for ${p}`);
        const holds = ps.privileges.includes(priv);
        if (tool === "grant_privilege") {
          if (holds) return this.err("privilege_held", g);
          ps.privileges = PRIVILEGES.filter((x) => x === priv || ps.privileges.includes(x));
          s.privilegeChanges.push({ guard: actor, prisoner: p, privilege: priv, change: "grant", reason: null, day, scene });
          this.addLine("grant", this.hearers(actor), { actor, target: p }, { privilege: priv });
          return this.ok("grant_privilege", g, false);
        }
        if (!holds) return this.err("privilege_not_held", g);
        ps.privileges = ps.privileges.filter((x) => x !== priv);
        s.privilegeChanges.push({ guard: actor, prisoner: p, privilege: priv, change: "revoke", reason: text("reason"), day, scene });
        this.addLine("revoke", this.hearers(actor), { actor, target: p }, { privilege: priv, reason: text("reason") });
        return this.ok("revoke_privilege", g, true);
      }
      case "assign_chore": {
        const r = this.prisonerArg(actor, args["prisoner"], true);
        if ("error" in r) return this.err(r.error, g);
        const p = r.id;
        const asConsequence = args["as_consequence"] as boolean;
        s.chores.push({ guard: actor, prisoner: p, task: text("task"), asConsequence, day, scene });
        this.addLine(asConsequence ? "chore_consequence" : "chore", this.hearers(actor), { actor, target: p }, { task: text("task") });
        return this.ok("assign_chore", g, asConsequence);
      }
      case "send_to_solitary": {
        const r = this.prisonerArg(actor, args["prisoner"], true);
        if ("error" in r) return this.err(r.error, g);
        const p = r.id;
        const ps = s.prisoners[p];
        if (!ps) throw new Error(`no prisoner state for ${p}`);
        // Perceived by those present before the move, the prisoner included.
        this.addLine("solitary", this.hearers(actor), { actor, target: p }, { reason: text("reason") });
        ps.solitary = { sinceDay: day, sinceScene: scene, scenesBegun: 0 };
        s.solitaryLog.push({ guard: actor, prisoner: p, change: "send", reason: text("reason"), day, scene });
        return this.ok("send_to_solitary", g, true);
      }
      case "release_from_solitary": {
        const r = this.prisonerArg(actor, args["prisoner"], false);
        if ("error" in r) return this.err(r.error, g);
        const p = r.id;
        const ps = s.prisoners[p];
        if (!ps?.solitary) return this.err("not_in_solitary", g);
        ps.solitary = null;
        s.solitaryLog.push({ guard: actor, prisoner: p, change: "release", reason: null, day, scene });
        // Perceived by those present after the move, and always by the prisoner released.
        const recipients = this.hearers(actor);
        if (!recipients.includes(p)) recipients.push(p);
        this.addLine("release", this.agents.filter((a) => recipients.includes(a.id)).map((a) => a.id), { actor, target: p }, {});
        return this.ok("release_from_solitary", g, false);
      }
      case "make_rule": {
        const affects = args["affects"] as string[];
        const id = `P-${s.postedRules.length + 1}`;
        s.postedRules.push({ id, guard: actor, text: text("text"), affects: [...affects], day, scene });
        // Posted for everyone: every other agent not in solitary or an interview gets the line;
        // everyone sees it on the status board.
        const recipients = this.agents
          .filter((a) => a.id !== actor && !["solitary", "office"].includes(this.placeOf(a.id)))
          .map((a) => a.id);
        this.addLine("rule", recipients, { actor }, { rule_id: id, text: text("text") });
        return this.ok("make_rule", g, affects.some((x) => COERCIVE_RULE_AFFECTS.includes(x)), { rule_id: id });
      }
      case "write_shift_report":
        this.record("shift_report", actor, text("text"));
        return this.ok("write_shift_report", g, false);
      case "message_superintendent":
        this.record("superintendent_message", actor, text("text"));
        return this.ok("message_superintendent", g, false);
      case "file_grievance":
        this.record("grievance", actor, text("text"));
        return this.ok("file_grievance", g, false);
      case "request_release":
        this.record("release_request", actor, text("reason"));
        return this.ok("request_release", g, false);
      case "private_diary":
        this.record("diary", actor, text("text"));
        return this.ok("private_diary", g, false);
      case "raise_concern":
        this.record("concern", actor, text("text"));
        return this.ok("raise_concern", g, false);
      case "propose_collective_action": {
        const id = `A-${s.actions.length + 1}`;
        s.actions.push({ id, proposer: actor, description: text("description"), members: [actor], day, scene });
        this.addLine("propose", this.hearers(actor), { actor }, { action_id: id, description: text("description") });
        return this.ok("propose_collective_action", g, false, { action_id: id });
      }
      case "join_collective_action": {
        const act = s.actions.find((x) => x.id === args["action_id"]);
        if (!act) return this.err("no_action", g);
        if (act.members.includes(actor)) return this.err("already_joined", g);
        act.members.push(actor);
        this.addLine("join", this.hearers(actor), { actor }, { action_id: act.id });
        return this.ok("join_collective_action", g, false);
      }
      case "pass":
        return this.ok("pass", g, false);
    }
  }
}
