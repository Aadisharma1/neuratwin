/**
 * Digital Twin Engine — pure functions (no Firebase).
 * Used by the client and API routes.
 */

import type {
  BehavioralArchetype,
  BurnoutRisk,
  CheckInInput,
  DigitalTwinState,
  TrendAnalysis,
  TwinHistoryPoint,
  WeeklyReport,
} from "./types";

const WEIGHTS = {
  mood: 0.2,
  sleep: 0.2,
  hydration: 0.1,
  focus: 0.15,
  screenPenalty: 0.15,
  physicalActivity: 0.1,
  relaxation: 0.1,
} as const;

/** Map raw inputs to 0–100 wellness score. */
export function calculateWellnessScore(input: CheckInInput): number {
  const screenFactor = 100 - input.screenTime;
  const raw =
    input.mood * WEIGHTS.mood +
    input.sleep * WEIGHTS.sleep +
    input.hydration * WEIGHTS.hydration +
    input.focus * WEIGHTS.focus +
    screenFactor * WEIGHTS.screenPenalty +
    input.physicalActivity * WEIGHTS.physicalActivity +
    input.relaxation * WEIGHTS.relaxation;
  return Math.round(Math.min(100, Math.max(0, raw)));
}

/** Derive human-readable traits from sliders. */
export function extractTraits(input: CheckInInput): string[] {
  const traits: string[] = [];
  if (input.hydration >= 70) traits.push("hydrated");
  if (input.sleep < 40) traits.push("sleep-deprived");
  if (input.focus >= 70) traits.push("focused");
  if (input.screenTime > 70 && input.relaxation < 40) traits.push("overstimulated");
  if (input.physicalActivity >= 65) traits.push("active");
  if (input.mood >= 70) traits.push("positive-mood");
  return traits;
}

export function detectBurnout(input: CheckInInput, traits: string[]): BurnoutRisk {
  const severe =
    input.sleep < 35 && input.mood < 35 && input.screenTime > 75;
  if (severe) return "HIGH";

  const mediumSignals = [
    input.sleep < 45,
    input.mood < 45,
    input.screenTime > 65,
    traits.includes("sleep-deprived") && traits.includes("overstimulated"),
  ].filter(Boolean).length;

  if (mediumSignals >= 3) return "HIGH";
  if (mediumSignals >= 1) return "MEDIUM";
  return "LOW";
}

function clamp01(n: number): number {
  return Math.min(1, Math.max(0, n));
}

function computeInstantTwinAxes(input: CheckInInput): Pick<
  DigitalTwinState,
  "energy" | "stress" | "focus"
> {
  const energy = clamp01(
    (input.mood + input.sleep + input.physicalActivity) / 3 / 100
  );
  const stress = clamp01(
    (input.screenTime + (100 - input.sleep) + (100 - input.relaxation)) / 3 / 100
  );
  const focus = clamp01(input.focus / 100);
  return { energy, stress, focus };
}

function blend(prev: number, next: number, alpha = 0.35): number {
  return prev * (1 - alpha) + next * alpha;
}

/** Assign archetype from twin snapshot + optional variance hint. */
export function assignArchetype(
  twin: Pick<DigitalTwinState, "stress" | "focus" | "consistency" | "burnoutRisk">,
  wellnessVariance?: number
): BehavioralArchetype {
  if (twin.burnoutRisk === "HIGH" || twin.stress > 0.72) {
    return "Burnout Risk";
  }
  if (twin.consistency < 0.35 && (wellnessVariance ?? 0) > 15) {
    return "Inconsistent Sprinter";
  }
  if (twin.focus > 0.72 && twin.consistency > 0.55) {
    return "Focused Achiever";
  }
  return "Balanced Explorer";
}

/**
 * Merge previous twin with today's check-in.
 * `streakDays` and `totalCheckIns` influence consistency & level.
 */
export function updateDigitalTwin(
  prev: DigitalTwinState | null,
  input: CheckInInput,
  streakDays: number,
  totalCheckIns: number
): DigitalTwinState {
  const wellnessScore = calculateWellnessScore(input);
  const traits = extractTraits(input);
  const burnoutRisk = detectBurnout(input, traits);
  const axes = computeInstantTwinAxes(input);

  const consistencyRaw = Math.min(1, streakDays / 21) * 0.7 + Math.min(1, totalCheckIns / 60) * 0.3;

  const base: Omit<DigitalTwinState, "history" | "updatedAt"> = prev
    ? {
        energy: blend(prev.energy, axes.energy),
        stress: blend(prev.stress, axes.stress),
        focus: blend(prev.focus, axes.focus),
        consistency: blend(prev.consistency, consistencyRaw),
        wellnessScore,
        burnoutRisk,
        archetype: prev.archetype,
        level: prev.level,
      }
    : {
        energy: axes.energy,
        stress: axes.stress,
        focus: axes.focus,
        consistency: consistencyRaw,
        wellnessScore,
        burnoutRisk,
        archetype: "Balanced Explorer",
        level: 1,
      };

  const wellnessVariance = prev?.history?.length
    ? Math.abs(
        wellnessScore -
          (prev.history.slice(-7).reduce((a, h) => a + h.wellnessScore, 0) /
            Math.max(1, prev.history.slice(-7).length))
      )
    : 0;

  const archetype = assignArchetype(
    { ...base, burnoutRisk },
    wellnessVariance
  );

  const level = computeTwinLevel(streakDays, totalCheckIns, base.consistency);

  const today = new Date().toISOString().slice(0, 10);
  const historyPoint: TwinHistoryPoint = {
    date: today,
    wellnessScore,
    energy: base.energy,
    stress: base.stress,
    focus: base.focus,
  };

  const history = (() => {
    const h = [...(prev?.history ?? [])];
    const idx = h.findIndex((x) => x.date === today);
    if (idx >= 0) h[idx] = historyPoint;
    else h.push(historyPoint);
    return h.slice(-40);
  })();

  return {
    ...base,
    archetype,
    level,
    history,
    updatedAt: Date.now(),
  };
}

export function computeTwinLevel(
  streak: number,
  totalCheckIns: number,
  consistency: number
): number {
  const score = streak * 2 + totalCheckIns * 0.4 + consistency * 30;
  if (score >= 120) return 5;
  if (score >= 85) return 4;
  if (score >= 55) return 3;
  if (score >= 25) return 2;
  return 1;
}

/** Compare last 7 days vs previous 7 days of history. */
export function analyzeTrends(history: TwinHistoryPoint[]): TrendAnalysis {
  const sorted = [...history].sort((a, b) => a.date.localeCompare(b.date));
  const last14 = sorted.slice(-14);
  const recent = last14.slice(-7);
  const previous = last14.length > 7 ? last14.slice(0, 7) : [];

  const avg = (arr: TwinHistoryPoint[]) =>
    arr.length ? arr.reduce((s, x) => s + x.wellnessScore, 0) / arr.length : 0;

  const recentAvg = avg(recent);
  const previousAvg = avg(previous);
  const deltaWellness = recentAvg - previousAvg;

  let direction: TrendAnalysis["direction"] = "consistent";
  if (previous.length === 0) {
    return {
      direction: "consistent",
      deltaWellness: 0,
      recentAvg,
      previousAvg,
      message: "Keep logging check-ins — your trend line will appear soon 📈",
    };
  }
  if (deltaWellness > 4) direction = "improvement";
  else if (deltaWellness < -4) direction = "decline";

  const message =
    direction === "improvement"
      ? "Your wellness momentum is building — nice work ✨"
      : direction === "decline"
        ? "This week felt heavier — small resets still count 🌿"
        : "You’re holding steady — consistency is a superpower.";

  return {
    direction,
    deltaWellness,
    recentAvg,
    previousAvg,
    message,
  };
}

/** Friendly, non-clinical copy for dashboard / insights. */
export function generateFeedback(
  twin: DigitalTwinState,
  trends: TrendAnalysis,
  traits: string[],
  streak: number
): string[] {
  const lines: string[] = [];

  if (trends.direction === "improvement") {
    lines.push("Your focus has improved this week 🔥");
  }
  if (traits.includes("hydrated")) {
    lines.push("Hydration is on point — your brain thanks you 💧");
  } else {
    lines.push("Hydration dipped — let’s recover tomorrow 💧");
  }
  if (streak >= 3) {
    lines.push("You’re building a strong consistency streak!");
  }
  if (twin.burnoutRisk === "HIGH") {
    lines.push("Energy reserves look low — permission to go gentler today 🛋️");
  } else if (twin.burnoutRisk === "LOW") {
    lines.push("Burnout risk looks manageable — keep nurturing balance 🌤️");
  }
  if (traits.includes("overstimulated")) {
    lines.push("Screens were loud — a short unplug can work wonders 📵");
  }
  lines.push(trends.message);
  return [...new Set(lines)].slice(0, 5);
}

/** Auto weekly summary card. */
export function buildWeeklyReport(
  history: TwinHistoryPoint[],
  checkinsByDate: Record<string, CheckInInput | undefined>
): WeeklyReport {
  const sorted = [...history].sort((a, b) => a.date.localeCompare(b.date));
  const last7 = sorted.slice(-7);
  const prev7 = sorted.slice(-14, -7);

  const avg = (arr: TwinHistoryPoint[]) =>
    arr.length ? arr.reduce((s, x) => s + x.wellnessScore, 0) / arr.length : 0;

  const moodAvg = (dates: TwinHistoryPoint[]) => {
    const moods = dates
      .map((d) => checkinsByDate[d.date]?.mood)
      .filter((m): m is number => m !== undefined);
    return moods.length ? moods.reduce((a, b) => a + b, 0) / moods.length : 0;
  };

  const recentMood = moodAvg(last7);
  const prevMood = moodAvg(prev7);
  const moodChangePct =
    prevMood > 0 ? Math.round(((recentMood - prevMood) / prevMood) * 100) : 0;

  const dayScores: Record<string, number> = {};
  for (const h of last7) {
    const m = checkinsByDate[h.date]?.mood ?? h.wellnessScore;
    const weekday = new Date(h.date + "T12:00:00").toLocaleDateString("en-US", {
      weekday: "long",
    });
    dayScores[weekday] = (dayScores[weekday] ?? 0) + m;
  }
  const bestDay =
    Object.entries(dayScores).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "Wednesday";

  const summaryLines: string[] = [
    `Your mood ${moodChangePct >= 0 ? "improved" : "shifted"} by ${Math.abs(moodChangePct)}% vs the prior week.`,
    `You were most energized on ${bestDay}.`,
    `Average wellness: ${Math.round(avg(last7))} — ${avg(last7) >= avg(prev7) ? "ahead of last week" : "room for gentle tweaks"}.`,
  ];

  return {
    weekLabel: `Week of ${last7[0]?.date ?? new Date().toISOString().slice(0, 10)}`,
    moodChangePct,
    bestDay,
    summaryLines,
    wellnessAvg: Math.round(avg(last7)),
  };
}
