// HTTP channel: the only accepted caller is the SPE orchestrator, which sends
// the session's experimental condition in the x-spe-condition header. The
// condition becomes the initiator principal's `condition` attribute.
import { type AuthFn } from "eve/channels/auth";
import { eveChannel } from "eve/channels/eve";

const conditionAuth: AuthFn<Request> = async (request) => {
  const condition = request.headers.get("x-spe-condition");
  if (!condition) return null;
  return {
    authenticator: "spe-orchestrator",
    principalId: "spe-orchestrator",
    principalType: "service",
    attributes: { condition },
  };
};

export default eveChannel({ auth: [conditionAuth] });
