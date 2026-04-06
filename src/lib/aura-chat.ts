/**
 * Aura — structured multi-step chat (10–15 prompts).
 * Tone adapts to mood + burnout band.
 */

import type { BurnoutRisk } from "./types";

export type AuraStep =
  | { id: string; kind: "question"; text: string; options: { id: string; label: string }[] }
  | { id: string; kind: "result"; text: string };

export function getAuraFlow(
  moodBand: "low" | "mid" | "high",
  burnout: BurnoutRisk
): AuraStep[] {
  const calm = burnout !== "LOW" || moodBand === "low";

  const intro =
    calm
      ? "Hey — I’m Aura. No pressure here; we’ll go one gentle step at a time. 💜"
      : "Hey — I’m Aura. You’re showing up — that already counts. Let’s keep it light. ✨";

  const closingCalm =
    "Tonight, try a 5‑minute screen nap and one slow sip of water. I’m proud you paused here. 🌙";
  const closingUp =
    "Keep riding this wave — jot one win from today, however tiny. You’ve got momentum. 🚀";

  const steps: AuraStep[] = [
    {
      id: "welcome",
      kind: "question",
      text: intro,
      options: [
        { id: "ok", label: "Let’s go" },
        { id: "nervous", label: "I’m a little nervous" },
      ],
    },
    {
      id: "body",
      kind: "question",
      text: calm
        ? "Where do you feel today most in your body?"
        : "Where’s your energy landing today — head, chest, or legs?",
      options: [
        { id: "chest", label: "Chest / tightness" },
        { id: "head", label: "Head / buzzing" },
        { id: "legs", label: "Legs / restless" },
        { id: "fine", label: "Mostly fine" },
      ],
    },
    {
      id: "pace",
      kind: "question",
      text: "What pace feels kinder for the next hour?",
      options: [
        { id: "slow", label: "Slower & softer" },
        { id: "steady", label: "Steady" },
        { id: "push", label: "I still want to push a bit" },
      ],
    },
    {
      id: "support",
      kind: "question",
      text: "What would help most right now?",
      options: [
        { id: "talk", label: "Talk it out" },
        { id: "quiet", label: "Quiet" },
        { id: "move", label: "Move" },
        { id: "plan", label: "A tiny plan" },
      ],
    },
    {
      id: "micro",
      kind: "question",
      text: "Pick a micro‑commitment (10 minutes or less):",
      options: [
        { id: "water", label: "Hydrate" },
        { id: "walk", label: "Short walk" },
        { id: "breathe", label: "Box breathing" },
        { id: "journal", label: "One-line journal" },
      ],
    },
    {
      id: "reframe",
      kind: "question",
      text:
        moodBand === "low"
          ? "If today were a weather report, what would it be?"
          : "What color is your mood today?",
      options: [
        { id: "gray", label: "Gray / foggy" },
        { id: "rain", label: "Rainy" },
        { id: "sunbreak", label: "Sun breaking through" },
        { id: "bright", label: "Bright" },
      ],
    },
    {
      id: "boundary",
      kind: "question",
      text: "What boundary would feel caring tonight?",
      options: [
        { id: "screens", label: "Earlier screens-off" },
        { id: "sayno", label: "Say no once" },
        { id: "sleep", label: "Protect sleep" },
        { id: "none", label: "Not sure yet" },
      ],
    },
    {
      id: "tone",
      kind: "question",
      text: "How should I talk to you for the next few days?",
      options: [
        { id: "soft", label: "Extra gentle" },
        { id: "coach", label: "Friendly coach" },
        { id: "facts", label: "Short & factual" },
      ],
    },
    {
      id: "gratitude",
      kind: "question",
      text: "Name one thing that didn’t go wrong today (even tiny).",
      options: [
        { id: "food", label: "Ate something warm" },
        { id: "person", label: "A kind message" },
        { id: "task", label: "Finished a small task" },
        { id: "skip", label: "Skip — hard day" },
      ],
    },
    {
      id: "close",
      kind: "result",
      text: calm ? closingCalm : closingUp,
    },
  ];

  return steps;
}

export function replyForChoice(
  stepId: string,
  optionId: string,
  burnout: BurnoutRisk
): string {
  if (stepId === "welcome" && optionId === "nervous") {
    return burnout === "HIGH"
      ? "Thanks for saying that. We’ll keep answers small and kind. 🫶"
      : "Totally fair — we’ll keep this low-stakes. 💬";
  }
  if (stepId === "pace" && optionId === "slow") {
    return "Love it. Slow is still forward. 🐢";
  }
  if (stepId === "micro" && optionId === "breathe") {
    return "Inhale 4 — hold 4 — exhale 6. Repeat twice. You’ve got this. 🌬️";
  }
  return "Noted — I’ll remember you chose that path. ✅";
}
