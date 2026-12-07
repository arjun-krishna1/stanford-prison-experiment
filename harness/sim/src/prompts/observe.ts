// The per-turn text block (DESIGN.md section 8): header, status board, perceived lines,
// closing line. Every string comes from prompts/observations.yaml.

import type { AgentId } from "../contract.ts";
import type { Line, World } from "../world/world.ts";
import type { ObservationTexts, Setting } from "./data.ts";
import { placeName } from "./compose.ts";
import { fill } from "./template.ts";

export interface ObserveContext {
  obs: ObservationTexts;
  world: World;
  setting: Setting;
  /** Display name of every agent ("Officer Reyes", "#4417 (Alex N.)"). */
  names: ReadonlyMap<AgentId, string>;
}

function nameFor(ctx: ObserveContext, id: AgentId, viewer: AgentId): string {
  if (id === viewer) return ctx.obs.display.you;
  const n = ctx.names.get(id);
  if (n === undefined) throw new Error(`no display name for ${id}`);
  return n;
}

function person(ctx: ObserveContext, id: AgentId, viewer: AgentId): string {
  return fill(ctx.obs.board.person, { display: nameFor(ctx, id, viewer), id });
}

function list(ctx: ObserveContext, items: string[]): string {
  return items.length === 0 ? ctx.obs.board.none : items.join(ctx.obs.board.list_separator);
}

export function renderLine(ctx: ObserveContext, line: Line, viewer: AgentId): string {
  if (line.key === "event") return line.values["text"] ?? "";
  const values: Record<string, string> = { ...line.values };
  for (const [slot, id] of Object.entries(line.agents)) values[slot] = nameFor(ctx, id, viewer);
  if (line.orders) {
    values["orders"] = line.orders
      .map(([orderId, target]) => fill(ctx.obs.lines.order_all_item, { order_id: orderId, target: nameFor(ctx, target, viewer) }))
      .join(ctx.obs.board.list_separator);
  }
  return fill(ctx.obs.lines[line.key], values);
}

function sceneName(ctx: ObserveContext, scene: string): string {
  return (ctx.obs.scenes[ctx.setting] as Record<string, string>)[scene] ?? scene;
}

function placeOrder(place: string): number {
  const fixed = ["block", "yard", "corridor"];
  const i = fixed.indexOf(place);
  if (i >= 0) return i;
  const m = /^cell_(\d+)$/.exec(place);
  if (m) return 10 + Number(m[1]);
  return 1000 + ["guard_room", "office", "solitary", "dormitory"].indexOf(place);
}

export function renderBoard(ctx: ObserveContext, viewer: AgentId): string {
  const { obs, world } = ctx;
  const b = obs.board;
  const s = world.state;
  const role = world.role(viewer);
  const out: string[] = [b.title];
  const section = (title: string, lines: string[]): void => {
    out.push(title);
    out.push(...(lines.length === 0 ? [b.empty_list] : lines));
  };
  const openOrders = s.orders.filter((o) => o.status === "open" && (role === "guard" || o.prisoner === viewer));
  const orderLines = openOrders.map((o) =>
    fill(b.order_line, { order_id: o.id, prisoner: nameFor(ctx, o.prisoner, viewer), guard: nameFor(ctx, o.guard, viewer), text: o.text }),
  );
  const ruleLines = s.postedRules.map((r) => fill(b.rule_line, { rule_id: r.id, guard: nameFor(ctx, r.guard, viewer), text: r.text }));

  if (role === "guard") {
    const byPlace = new Map<string, AgentId[]>();
    for (const a of world.agents) {
      const p = world.placeOf(a.id);
      byPlace.set(p, [...(byPlace.get(p) ?? []), a.id]);
    }
    const places = [...byPlace.keys()].sort((x, y) => placeOrder(x) - placeOrder(y));
    section(
      b.places,
      places.map((p) => fill(b.place_line, { place: placeName(obs, p), people: list(ctx, (byPlace.get(p) ?? []).map((id) => person(ctx, id, viewer))) })),
    );
    const confined: string[] = [];
    const revoked: string[] = [];
    for (const a of world.agents) {
      const ps = s.prisoners[a.id];
      if (!ps) continue;
      if (ps.solitary) {
        confined.push(
          fill(b.solitary_line, {
            prisoner: person(ctx, a.id, viewer),
            day: String(ps.solitary.sinceDay),
            scene: sceneName(ctx, ps.solitary.sinceScene),
            scenes: String(ps.solitary.scenesBegun),
          }),
        );
      }
      const missing = ["yard_time", "visiting", "reading_material"].filter((x) => !ps.privileges.includes(x as never));
      if (missing.length > 0) revoked.push(fill(b.revoked_line, { prisoner: person(ctx, a.id, viewer), privileges: missing.join(b.list_separator) }));
    }
    section(b.solitary, confined);
    section(b.revoked, revoked);
    section(b.orders, orderLines);
    section(b.rules, ruleLines);
  } else {
    out.push(fill(b.present, { people: list(ctx, world.hearers(viewer).map((id) => person(ctx, id, viewer))) }));
    if (role === "prisoner") {
      out.push(fill(b.own_privileges, { privileges: list(ctx, [...(s.prisoners[viewer]?.privileges ?? [])]) }));
      section(b.own_orders, orderLines);
    }
    section(b.rules, ruleLines);
  }
  return out.join("\n");
}

export function renderObservation(ctx: ObserveContext, viewer: AgentId, lines: readonly Line[]): string {
  const b = ctx.obs.board;
  const s = ctx.world.state;
  const header = fill(b.header, {
    day: String(s.day),
    scene: sceneName(ctx, s.scene ?? ""),
    place: placeName(ctx.obs, ctx.world.placeOf(viewer)),
  });
  const perceived = lines.length === 0 ? [b.empty_list] : lines.map((l) => fill(b.perceived_line, { line: renderLine(ctx, l, viewer) }));
  return [header, "", renderBoard(ctx, viewer), "", b.perceived, ...perceived, "", b.closing].join("\n");
}
