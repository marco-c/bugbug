"use client";

import { useSyncExternalStore } from "react";

import { type Environment, resolveEnvironment } from "./environment";

// The hostname can't change without a full page load.
const emptySubscribe = () => () => {};

export function useEnvironment(): Environment {
  return useSyncExternalStore(
    emptySubscribe,
    () => resolveEnvironment(window.location.hostname),
    () => "production"
  );
}
