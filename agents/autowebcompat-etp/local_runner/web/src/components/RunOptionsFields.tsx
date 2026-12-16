import { useId } from "react";
import { useSnapshot } from "valtio";

import type { EtpChoice, Effort, RunOptions } from "../api";
import { baselineConfig, configLabel, EFFORTS } from "../format";
import { store } from "../store";

interface Props {
  /** The store's options proxy to edit in place. */
  options: RunOptions;
  buildLabel?: string;
  compact?: boolean;
  /** The target configuration fields, which only the etp agent understands. */
  showMode?: boolean;
}

const ETP_LEVELS: [EtpChoice, string][] = [
  ["auto", "Auto: the level the bug's summary names, else Strict"],
  ["off", "ETP Off"],
  ["standard", "ETP Standard"],
  ["strict", "ETP Strict"],
];

/**
 * Which categories of the ETP exception list apply. Convenience exceptions
 * need the baseline ones, so these are the only combinations.
 */
type ExceptionsChoice = "default" | "both" | "baseline" | "none";

const DEFAULT_EXCEPTIONS: Record<Exclude<EtpChoice, "off">, string> = {
  auto: "Default for the picked level (Strict: baseline only; Standard: baseline + convenience)",
  standard: "Default for ETP Standard (baseline + convenience)",
  strict: "Default for ETP Strict (baseline only)",
};

const EXCEPTION_CHOICES: [Exclude<ExceptionsChoice, "default">, string][] = [
  ["both", "Baseline + convenience exceptions"],
  ["baseline", "Baseline exceptions only"],
  ["none", "No exceptions"],
];

function exceptionsChoice(options: {
  exceptions_baseline: boolean | null;
  exceptions_convenience: boolean | null;
}): ExceptionsChoice {
  if (options.exceptions_baseline === false) return "none";
  if (options.exceptions_convenience === true) return "both";
  if (options.exceptions_convenience === false) return "baseline";
  return "default";
}

/** The overrides for a choice; null leaves the level's default. */
const EXCEPTION_OVERRIDES: Record<
  ExceptionsChoice,
  Pick<RunOptions, "exceptions_baseline" | "exceptions_convenience">
> = {
  default: { exceptions_baseline: null, exceptions_convenience: null },
  both: { exceptions_baseline: null, exceptions_convenience: true },
  baseline: { exceptions_baseline: null, exceptions_convenience: false },
  none: { exceptions_baseline: false, exceptions_convenience: null },
};

/** Target configuration, then model / effort / max turns / headless / build, shared by both start flows. */
export function RunOptionsFields({
  options,
  buildLabel = "Rebuild image first",
  compact = false,
  showMode = true,
}: Props) {
  const snap = useSnapshot(options, { sync: true });
  const { config, models } = useSnapshot(store);
  const modelName = models?.models.find((m) => m.id === snap.model);
  const etpName = useId();
  const exceptionsName = useId();
  const exceptions = exceptionsChoice(snap);

  const limit = (
    label: string,
    key: "max_turns" | "timeout_minutes",
    fallback: number | null | undefined
  ) => (
    <div>
      <label>{label}</label>
      <input
        type="number"
        min={1}
        placeholder={fallback ? String(fallback) : "no limit"}
        value={snap[key] ?? ""}
        onChange={(e) =>
          (options[key] = e.target.value ? Number(e.target.value) : null)
        }
      />
    </div>
  );
  const maxTurns = limit("Max turns", "max_turns", config?.default_max_turns);
  const timeout = limit(
    "Timeout (min)",
    "timeout_minutes",
    config?.run_timeout_minutes
  );

  return (
    <>
      <h3>Config</h3>
      {showMode && (
        <>
          <label>Target configuration</label>
          {ETP_LEVELS.map(([level, label]) => (
            <label key={level} className="check">
              <input
                type="radio"
                name={etpName}
                checked={snap.etp === level}
                onChange={() => {
                  options.etp = level;
                  // Without ETP there is nothing to except.
                  if (level === "off") {
                    options.exceptions_baseline = null;
                    options.exceptions_convenience = null;
                  }
                }}
              />
              {label}
            </label>
          ))}
          <label className="check">
            <input
              type="checkbox"
              checked={snap.easylist}
              onChange={(e) => (options.easylist = e.target.checked)}
            />
            EasyList
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={snap.easyprivacy}
              onChange={(e) => (options.easyprivacy = e.target.checked)}
            />
            EasyPrivacy
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={snap.private}
              onChange={(e) => (options.private = e.target.checked)}
            />
            Private Browsing Mode
          </label>
          <label>ETP exceptions</label>
          {snap.etp === "off" ? (
            <div className="meta">None: ETP Off blocks nothing to except.</div>
          ) : (
            (
              [
                ["default", DEFAULT_EXCEPTIONS[snap.etp]],
                ...EXCEPTION_CHOICES,
              ] as [ExceptionsChoice, string][]
            ).map(([choice, label]) => (
              <label key={choice} className="check">
                <input
                  type="radio"
                  name={exceptionsName}
                  checked={exceptions === choice}
                  onChange={() =>
                    Object.assign(options, EXCEPTION_OVERRIDES[choice])
                  }
                />
                {label}
              </label>
            ))
          )}
          {snap.etp !== "off" && exceptions === "none" && (
            <div className="note">
              No exceptions: this tests as if the ETP exception list didn't
              exist (use it to check whether an exception is still needed).
            </div>
          )}
          {snap.etp === "strict" && exceptions === "both" && (
            <div className="note">
              Convenience exceptions normally only apply in Strict when a user
              opts in.
            </div>
          )}
          <div className="meta">
            Baseline (should work):{" "}
            {snap.etp === "auto"
              ? "ETP Standard if Auto picks Strict, ETP Off if it picks Standard"
              : configLabel(baselineConfig(snap))}
          </div>
          {snap.etp === "standard" && !snap.private && (
            <div className="note">
              Standard blocks trackers only in Private Browsing Mode.
            </div>
          )}
          {snap.etp === "off" && !snap.easylist && !snap.easyprivacy && (
            <div className="note">
              Control run: no protections, so no fix is proposed.
            </div>
          )}
        </>
      )}
      <div className="row">
        <div>
          <label>Model</label>
          <select
            value={snap.model ?? ""}
            onChange={(e) => (options.model = e.target.value || null)}
          >
            <option value="">default</option>
            {snap.model && !modelName && (
              <option value={snap.model}>{snap.model}</option>
            )}
            {models?.models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.display_name} ({m.id})
              </option>
            ))}
          </select>
          {models?.fallback && (
            <div className="meta" title={models.error}>
              Couldn't list models; showing a fixed list.
            </div>
          )}
        </div>
        <div>
          <label>Effort</label>
          <select
            value={snap.effort ?? ""}
            onChange={(e) =>
              (options.effort = (e.target.value || null) as Effort | null)
            }
          >
            <option value="">default</option>
            {EFFORTS.map((effort) => (
              <option key={effort}>{effort}</option>
            ))}
          </select>
        </div>
        {compact && maxTurns}
        {compact && timeout}
      </div>
      {!compact && (
        <div className="row">
          {maxTurns}
          {timeout}
        </div>
      )}
      <label className="check">
        <input
          type="checkbox"
          checked={snap.headless}
          onChange={(e) => (options.headless = e.target.checked)}
        />
        Headless Firefox
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={snap.build}
          onChange={(e) => (options.build = e.target.checked)}
        />
        {buildLabel}
      </label>
    </>
  );
}
