// Single source of truth for the selectable agents, shared by the trigger form
// (components/TriggerForm.tsx) and the recent-runs filter (components/RecentRuns.tsx)
// so the two dropdowns can never drift apart.
export const AGENTS = [
  { value: "bug-fix", label: "bug-fix" },
  { value: "autowebcompat-repro", label: "autowebcompat-repro" },
  { value: "autowebcompat-diagnosis", label: "autowebcompat-diagnosis" },
  { value: "autowebcompat-etp", label: "autowebcompat-etp" },
  {
    value: "autowebcompat-intervention",
    label: "autowebcompat-intervention",
  },
  { value: "build-repair", label: "build-repair" },
  { value: "frontend-triage", label: "frontend-triage" },
  { value: "gecko-triage", label: "gecko-triage" },
  { value: "perf-fix-scout", label: "perf-fix-scout" },
  { value: "perf-triage", label: "perf-triage" },
  { value: "test-repair", label: "test-repair" },
  { value: "test-repair-fix", label: "test-repair-fix" },
  { value: "test-plan-generator", label: "test-plan-generator" },
  {
    value: "uplift-resolve",
    label: "uplift-resolve",
  },
  { value: "dataset-eval", label: "dataset-eval" },
] as const;

export type AgentValue = (typeof AGENTS)[number]["value"];

export const AGENT_NAMES: readonly string[] = AGENTS.map((a) => a.value);

export const DEFAULT_RUNNER = "default";

// The runners each agent has besides "default": the other [[deploy.runner]]
// tables in agents/<agent>/hackbot.toml (agents.test.ts checks they match). A
// run goes to the default runner unless the request names another; hackbot-api
// refuses one that isn't applied in its environment.
export const AGENT_RUNNERS: Partial<Record<AgentValue, readonly string[]>> = {
  "autowebcompat-repro": ["android"],
  "autowebcompat-diagnosis": ["android"],
};

export function runnersFor(agent: string): string[] {
  return [DEFAULT_RUNNER, ...(AGENT_RUNNERS[agent as AgentValue] ?? [])];
}

// A run's label, naming its runner (a run's `inputs.runner`) unless it's the
// default one.
export function labelWithRunner(label: string, runner: unknown): string {
  return typeof runner === "string" && runner && runner !== DEFAULT_RUNNER
    ? `${label} (${runner})`
    : label;
}
