// The cost ledger and the budget guard, compatible with spe/ledger.py: same file, same line
// format (Python `json.dumps(record, sort_keys=True)`), same caps and environment variables.
//
// Appends are one `write` of the whole line on an O_APPEND descriptor, so concurrent writers
// (this process, other processes, the Python wrapper) never interleave inside a line. Python
// additionally takes an flock around its write; Node has no flock, and a single O_APPEND write
// of a line this size is atomic with respect to other appenders on Linux. Readers (ours and
// Python's) only consume complete lines, so a reader never sees a partial line as data.
import { closeSync, fstatSync, mkdirSync, openSync, readSync, constants as fsc, writeSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { BudgetExceededError, type Provider } from "../contract.ts";
import { pyIsoNow, pyJsonDumps } from "./pyjson.ts";

export const DEFAULT_LEDGER_PATH = fileURLToPath(new URL("../../../../ledger/ledger.jsonl", import.meta.url));
export const ENV_LEDGER_PATH = "SPE_LEDGER_PATH";
const DEFAULT_PROVIDER: Provider = "anthropic";

/** provider -> [cap environment variable, default monthly cap in USD] (spe.ledger.PROVIDER_CAPS). */
export const PROVIDER_CAPS: Record<Provider, [string, number]> = {
  anthropic: ["SPE_BUDGET_USD_MONTH", 100.0],
  openai: ["SPE_OPENAI_BUDGET_USD_MONTH", 50.0],
  hf: ["SPE_HF_BUDGET_USD_MONTH", 20.0],
};

export class BudgetConfigError extends Error {}

export function ledgerPath(env: NodeJS.ProcessEnv = process.env): string {
  const raw = (env[ENV_LEDGER_PATH] ?? "").trim();
  if (!raw) return DEFAULT_LEDGER_PATH;
  return raw.startsWith("~/") ? `${env.HOME ?? ""}${raw.slice(1)}` : raw;
}

export class Ledger {
  readonly path: string;
  private offset = 0;
  private inode: number | null = null;
  private byProviderMonth = new Map<string, number>();
  private byMonth = new Map<string, number>();
  private byRun = new Map<string, number>();
  /** Bytes parsed so far (lets tests prove reads are incremental). */
  bytesRead = 0;

  constructor(path?: string) {
    this.path = path ?? ledgerPath();
  }

  private static instances = new Map<string, Ledger>();
  /** One instance per path in this process, so incremental state is reused across calls. */
  static forPath(path?: string): Ledger {
    const p = path ?? ledgerPath();
    let l = Ledger.instances.get(p);
    if (!l) {
      l = new Ledger(p);
      Ledger.instances.set(p, l);
    }
    return l;
  }

  private reset(): void {
    this.offset = 0;
    this.inode = null;
    this.byProviderMonth.clear();
    this.byMonth.clear();
    this.byRun.clear();
  }

  /** Read bytes appended since the last refresh (by any process). */
  refresh(): void {
    let fd: number;
    try {
      fd = openSync(this.path, "r");
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === "ENOENT") {
        this.reset();
        return;
      }
      throw e;
    }
    try {
      const st = fstatSync(fd);
      let stale = st.ino !== this.inode || st.size < this.offset;
      if (!stale && this.offset > 0) {
        const b = Buffer.alloc(1);
        readSync(fd, b, 0, 1, this.offset - 1);
        stale = b[0] !== 0x0a; // rewritten in place
      }
      if (stale) {
        this.reset();
        this.inode = st.ino;
      }
      const len = st.size - this.offset;
      if (len <= 0) return;
      const buf = Buffer.alloc(len);
      let got = 0;
      while (got < len) {
        const n = readSync(fd, buf, got, len - got, this.offset + got);
        if (n === 0) break;
        got += n;
      }
      const end = buf.lastIndexOf(0x0a, got - 1);
      if (end < 0) return;
      const chunk = buf.subarray(0, end + 1).toString("utf8");
      for (const raw of chunk.split("\n")) {
        const line = raw.trim();
        if (!line) continue;
        let e: Record<string, unknown>;
        try {
          e = JSON.parse(line) as Record<string, unknown>;
        } catch {
          throw new Error(`${this.path}: corrupt ledger line near byte ${this.offset}`);
        }
        const cost = Number(e.cost_usd ?? 0) || 0;
        const month = String(e.ts ?? "").slice(0, 7);
        const provider = String(e.provider || DEFAULT_PROVIDER);
        this.byMonth.set(month, (this.byMonth.get(month) ?? 0) + cost);
        const pm = `${provider}|${month}`;
        this.byProviderMonth.set(pm, (this.byProviderMonth.get(pm) ?? 0) + cost);
        if (typeof e.run_id === "string") this.byRun.set(e.run_id, (this.byRun.get(e.run_id) ?? 0) + cost);
      }
      this.offset += end + 1;
      this.bytesRead += end + 1;
    } finally {
      closeSync(fd);
    }
  }

  /** Append one record as one line. `ts` is added in Python's isoformat when absent. */
  append(entry: Record<string, unknown>): { record: Record<string, unknown>; line: string } {
    const record: Record<string, unknown> = { ...entry };
    if (record.ts === undefined) record.ts = pyIsoNow();
    const line = pyJsonDumps(record, { sortKeys: true }) + "\n";
    const bytes = Buffer.from(line, "utf8");
    mkdirSync(dirname(this.path), { recursive: true });
    const fd = openSync(this.path, fsc.O_WRONLY | fsc.O_APPEND | fsc.O_CREAT, 0o644);
    try {
      const n = writeSync(fd, bytes, 0, bytes.length);
      if (n !== bytes.length) throw new Error(`short write to ledger ${this.path}`);
    } finally {
      closeSync(fd);
    }
    return { record, line };
  }

  monthTotal(provider?: Provider, now: Date = new Date()): number {
    this.refresh();
    const month = now.toISOString().slice(0, 7);
    if (provider === undefined) return this.byMonth.get(month) ?? 0;
    return this.byProviderMonth.get(`${provider}|${month}`) ?? 0;
  }

  runTotal(runId: string): number {
    this.refresh();
    return this.byRun.get(runId) ?? 0;
  }
}

function envCap(name: string, dflt: number, env: NodeJS.ProcessEnv): number {
  const raw = env[name];
  if (raw === undefined || raw.trim() === "") return dflt;
  const v = Number(raw.trim());
  if (!Number.isFinite(v) || v < 0) throw new BudgetConfigError(`${name}=${JSON.stringify(raw)} must be a non-negative number`);
  return v;
}

/** spe.ledger.BudgetGuard: checked before every request; raises instead of sending. */
export class BudgetGuard {
  readonly ledger: Ledger;
  readonly provider: Provider;
  readonly monthCapUsd: number;
  readonly runCapUsd: number | null;

  constructor(opts: { ledger: Ledger; provider: Provider; monthCapUsd: number; runCapUsd?: number | null }) {
    this.ledger = opts.ledger;
    this.provider = opts.provider;
    this.monthCapUsd = opts.monthCapUsd;
    this.runCapUsd = opts.runCapUsd ?? null;
  }

  static fromEnv(opts: { provider: Provider; runCapUsd?: number | null; ledger?: Ledger; env?: NodeJS.ProcessEnv }): BudgetGuard {
    const env = opts.env ?? process.env;
    const cap = PROVIDER_CAPS[opts.provider];
    if (!cap) throw new BudgetConfigError(`no budget cap defined for provider ${opts.provider}`);
    if (opts.runCapUsd != null && opts.runCapUsd < 0) throw new BudgetConfigError("run cap must be non-negative");
    return new BudgetGuard({
      ledger: opts.ledger ?? Ledger.forPath(ledgerPath(env)),
      provider: opts.provider,
      monthCapUsd: envCap(cap[0], cap[1], env),
      runCapUsd: opts.runCapUsd ?? null,
    });
  }

  get capEnv(): string {
    return PROVIDER_CAPS[this.provider][0];
  }

  /** Throws BudgetExceededError if spent + estimate would exceed a cap. */
  check(runId: string | null, estimateUsd: number): void {
    const spent = this.ledger.monthTotal(this.provider);
    if (spent + estimateUsd > this.monthCapUsd) {
      throw new BudgetExceededError(
        `monthly ${this.provider} budget: spent $${spent.toFixed(4)} this month + up to $${estimateUsd.toFixed(4)} for this call ` +
          `exceeds ${this.capEnv}=$${this.monthCapUsd.toFixed(2)} (ledger: ${this.ledger.path})`,
      );
    }
    if (this.runCapUsd !== null) {
      if (runId === null) throw new BudgetExceededError("a per-run cap is set but the call has no run_id");
      const runSpent = this.ledger.runTotal(runId);
      if (runSpent + estimateUsd > this.runCapUsd) {
        throw new BudgetExceededError(
          `run budget: run ${JSON.stringify(runId)} spent $${runSpent.toFixed(4)} + up to $${estimateUsd.toFixed(4)} for this call exceeds the run cap $${this.runCapUsd.toFixed(2)}`,
        );
      }
    }
  }
}
