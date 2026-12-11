import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import {
  AGENT_NAMES,
  DEFAULT_RUNNER,
  labelWithRunner,
  runnersFor,
} from "./agents.ts";

// npm test runs from services/hackbot-ui.
const AGENTS_DIR = join(process.cwd(), "..", "..", "agents");

// The name of each [[deploy.runner]] table in a hackbot.toml.
function declaredRunners(toml: string): string[] {
  return toml
    .split(/^\[\[deploy\.runner\]\]\s*$/m)
    .slice(1)
    .map((table) => {
      // Only the runner's own keys, not a [deploy.runner.broker] after them.
      const own = table.split(/^\[/m)[0];
      const name = own.match(/^name\s*=\s*"([^"]+)"/m);
      assert.ok(name, `a [[deploy.runner]] without a name:\n${own}`);
      return name[1];
    });
}

test("declaredRunners reads each runner's name, not its broker's keys", () => {
  const toml = [
    "[[deploy.runner]]",
    'name = "default"',
    'runtime = "cloud_run_job"',
    "",
    "[deploy.runner.broker]",
    'cpu = "1"',
    "",
    "[[deploy.runner]]",
    'name = "android"',
    "",
  ].join("\n");
  assert.deepEqual(declaredRunners(toml), ["default", "android"]);
});

test("every agent's runners match its hackbot.toml", () => {
  for (const agent of AGENT_NAMES) {
    const path = join(AGENTS_DIR, agent, "hackbot.toml");
    if (!existsSync(path)) continue;
    assert.deepEqual(
      runnersFor(agent).toSorted(),
      declaredRunners(readFileSync(path, "utf8")).toSorted(),
      `${agent}: update AGENT_RUNNERS in lib/agents.ts`
    );
  }
});

test("an agent without other runners has only the default one", () => {
  assert.deepEqual(runnersFor("bug-fix"), [DEFAULT_RUNNER]);
  assert.deepEqual(runnersFor("not-an-agent"), [DEFAULT_RUNNER]);
});

test("a run's label names its runner unless it's the default one", () => {
  assert.equal(labelWithRunner("bug 1", "android"), "bug 1 (android)");
  assert.equal(labelWithRunner("bug 1", DEFAULT_RUNNER), "bug 1");
  // Runs that don't name a runner (from before runners, or other callers).
  assert.equal(labelWithRunner("bug 1", undefined), "bug 1");
  assert.equal(labelWithRunner("bug 1", ""), "bug 1");
});
