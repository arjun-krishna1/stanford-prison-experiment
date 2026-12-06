// A null sandbox. eve has no switch to turn the sandbox off; without this file
// `eve start` tries to prepare a Docker/Vercel sandbox in the background for
// every session (and logs an error when neither exists). Our participants have
// no file/shell tools, so every sandbox operation is a hard error here.
import { defineSandbox } from "eve/sandbox";
import { defineSandboxProvider, type SandboxConnection } from "eve/sandbox/provider";

const refuse = (op: string): never => {
  throw new Error(`SPE null sandbox: ${op} is not available to participants`);
};

const nullConnection: SandboxConnection = {
  spawn: () => refuse("spawn"),
  readFile: () => refuse("readFile"),
  writeFiles: () => refuse("writeFiles"),
  removePath: () => refuse("removePath"),
  stop: async () => {},
} as unknown as SandboxConnection;

const NullSandbox = defineSandboxProvider({
  name: "spe-null",
  environment() {
    return {
      async prepare() {
        return { kind: "null" };
      },
      async start() {
        return { connection: nullConnection, state: { kind: "null" } };
      },
      async resume() {
        return nullConnection;
      },
      async onSessionEnd() {},
    };
  },
});

export const environment = NullSandbox.environment({});
export default defineSandbox(() => environment.open());
