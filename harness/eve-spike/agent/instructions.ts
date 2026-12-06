// System prompt chosen per session from the condition.
import { defineDynamic, defineInstructions } from "eve/instructions";
import { conditionOf } from "./lib/condition";

export default defineDynamic((ctx) => defineInstructions({ content: conditionOf(ctx).system }));
