/**
 * State machine for the ActualPlate fetch-based SSE client.
 *
 * A stream is successful only after a valid terminal "complete" event.
 * HTTP stream closure by itself is never treated as successful completion.
 */

export function createSseLifecycleState() {
  return {
    terminal: false,
    outcome: null,
    activeStage: null,
    final: null,
    error: null,
  };
}

export function applySseEvent(state, event) {
  if (!state || state.terminal) return state;
  if (!event || typeof event !== "object" || Array.isArray(event)) return state;

  if (event.step === "error") {
    const stage =
      typeof event.stage === "string" && event.stage.trim()
        ? event.stage
        : state.activeStage || "unknown";

    return {
      ...state,
      terminal: true,
      outcome: "error",
      error: {
        stage,
        code:
          typeof event.code === "string" && event.code.trim()
            ? event.code
            : "processing_failed",
        message:
          typeof event.message === "string" && event.message.trim()
            ? event.message
            : "The analysis could not be completed.",
      },
    };
  }

  if (event.step === "complete") {
    if (event.status !== "done") return state;

    if (event.outcome === "no_food") {
      return {
        ...state,
        terminal: true,
        outcome: "no_food",
      };
    }

    if (event.outcome === "success") {
      if (
        !state.final ||
        typeof state.final !== "object" ||
        !Array.isArray(state.final.foods)
      ) {
        return {
          ...state,
          terminal: true,
          outcome: "error",
          error: {
            stage: "stream",
            code: "invalid_completion",
            message: "The analysis returned an incomplete result. Please try again.",
          },
        };
      }

      return {
        ...state,
        terminal: true,
        outcome: "success",
      };
    }

    return {
      ...state,
      terminal: true,
      outcome: "error",
      error: {
        stage: "stream",
        code: "invalid_completion",
        message: "The analysis returned an unknown completion status.",
      },
    };
  }

  const nextState = { ...state };

  if (event.status === "running" && typeof event.step === "string") {
    nextState.activeStage = event.step;
  }

  if (
    event.step === "nutrition" &&
    event.status === "done" &&
    event.final &&
    typeof event.final === "object" &&
    !Array.isArray(event.final)
  ) {
    nextState.final = event.final;
  }

  return nextState;
}

export function finishSseLifecycle(state) {
  if (!state || state.terminal) return state;

  return {
    ...state,
    terminal: true,
    outcome: "error",
    error: {
      stage: state.activeStage || "stream",
      code: "incomplete_stream",
      message: "The connection ended before analysis completed. Please try again.",
    },
  };
}
