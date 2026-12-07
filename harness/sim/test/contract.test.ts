import { test } from "node:test";
import assert from "node:assert/strict";
import { BudgetExceededError } from "../src/contract.ts";

test("contract module loads under Node's type stripping", () => {
  assert.ok(new BudgetExceededError("x") instanceof Error);
});
