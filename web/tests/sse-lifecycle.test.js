import test from "node:test";
import assert from "node:assert/strict";

import {
  applySseEvent,
  createSseLifecycleState,
  finishSseLifecycle,
} from "../sse-lifecycle.js";

const finalPayload = {
  foods: [{ food_name: "Pizza", mass_g: 180, nutrition: { calories: 420 } }],
  geometry: [],
  vlm_output: [],
  total_detected: 1,
  total_nutrition: {},
};

test("successful stream requires and retains final payload before completion", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, { step: "gemma", status: "running" });
  state = applySseEvent(state, { step: "nutrition", status: "running" });
  state = applySseEvent(state, {
    step: "nutrition",
    status: "done",
    final: finalPayload,
  });

  assert.equal(state.terminal, false);
  state = applySseEvent(state, {
    step: "complete",
    status: "done",
    outcome: "success",
  });

  assert.equal(state.terminal, true);
  assert.equal(state.outcome, "success");
  assert.equal(state.final, finalPayload);
  assert.equal(state.error, null);
});

test("no-food result is a distinct terminal outcome without a nutrition payload", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, { step: "gemma", status: "running" });
  state = applySseEvent(state, { step: "gemma", status: "done", data: [] });
  state = applySseEvent(state, {
    step: "complete",
    status: "done",
    outcome: "no_food",
  });

  assert.equal(state.terminal, true);
  assert.equal(state.outcome, "no_food");
  assert.equal(state.final, null);
});

test("stage failure is terminal and preserves safe stage, code, and message", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, { step: "dino", status: "running" });
  state = applySseEvent(state, {
    step: "error",
    status: "error",
    stage: "dino",
    code: "vision_service_unavailable",
    message: "Vision analysis service is temporarily unavailable.",
  });

  assert.equal(state.terminal, true);
  assert.equal(state.outcome, "error");
  assert.deepEqual(state.error, {
    stage: "dino",
    code: "vision_service_unavailable",
    message: "Vision analysis service is temporarily unavailable.",
  });
});

test("stream closure without a terminal event becomes an incomplete-stream error", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, { step: "nutrition", status: "running" });
  state = finishSseLifecycle(state);

  assert.equal(state.terminal, true);
  assert.equal(state.outcome, "error");
  assert.equal(state.error.stage, "nutrition");
  assert.equal(state.error.code, "incomplete_stream");
});

test("success completion without a final payload is rejected", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, {
    step: "complete",
    status: "done",
    outcome: "success",
  });

  assert.equal(state.terminal, true);
  assert.equal(state.outcome, "error");
  assert.equal(state.error.code, "invalid_completion");
});

test("events received after a terminal outcome cannot change the result", () => {
  let state = createSseLifecycleState();
  state = applySseEvent(state, {
    step: "complete",
    status: "done",
    outcome: "no_food",
  });
  const terminalState = state;
  state = applySseEvent(state, {
    step: "error",
    status: "error",
    stage: "gemma",
    message: "late event",
  });

  assert.equal(state, terminalState);
  assert.equal(state.outcome, "no_food");
});
