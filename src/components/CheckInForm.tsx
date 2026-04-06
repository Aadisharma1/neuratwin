"use client";

import { motion } from "framer-motion";
import { useState } from "react";
import type { CheckInInput } from "@/lib/types";

const fields: {
  key: keyof CheckInInput;
  label: string;
  hint: string;
}[] = [
  { key: "mood", label: "Mood", hint: "Overall emotional tone" },
  { key: "sleep", label: "Sleep", hint: "Quality / restfulness" },
  { key: "hydration", label: "Hydration", hint: "Fluids today" },
  { key: "focus", label: "Focus", hint: "Attention & clarity" },
  {
    key: "screenTime",
    label: "Screen load",
    hint: "Higher = more screen time",
  },
  { key: "physicalActivity", label: "Movement", hint: "Steps, stretch, workout" },
  { key: "relaxation", label: "Relaxation", hint: "Downtime, breath, hobbies" },
];

const initial: CheckInInput = {
  mood: 60,
  sleep: 60,
  hydration: 55,
  focus: 55,
  screenTime: 45,
  physicalActivity: 45,
  relaxation: 50,
};

export function CheckInForm({
  onSubmit,
  busy,
}: {
  onSubmit: (v: CheckInInput) => Promise<void>;
  busy?: boolean;
}) {
  const [values, setValues] = useState<CheckInInput>(initial);

  function set<K extends keyof CheckInInput>(key: K, v: number) {
    setValues((prev) => ({ ...prev, [key]: v }));
  }

  return (
    <form
      className="glass-card space-y-6 p-6 md:p-8"
      onSubmit={async (e) => {
        e.preventDefault();
        await onSubmit(values);
      }}
    >
      <div>
        <h2 className="text-xl font-semibold text-white">Daily check-in</h2>
        <p className="mt-1 text-sm text-white/70">
          Slide honestly — your twin learns from patterns, not perfection.
        </p>
      </div>
      <div className="space-y-5">
        {fields.map((f, i) => (
          <motion.div
            key={f.key}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.04 }}
          >
            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="text-sm font-medium text-white">{f.label}</p>
                <p className="text-xs text-white/55">{f.hint}</p>
              </div>
              <span className="text-sm tabular-nums text-amber-200">
                {Math.round(values[f.key])}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={values[f.key]}
              onChange={(e) => set(f.key, Number(e.target.value))}
              className="mt-2 w-full accent-amber-300"
            />
          </motion.div>
        ))}
      </div>
      <button
        type="submit"
        disabled={busy}
        className="w-full rounded-xl bg-white py-3 font-semibold text-violet-900 shadow-lg transition hover:bg-amber-100 disabled:opacity-60"
      >
        {busy ? "Saving…" : "Update my twin"}
      </button>
    </form>
  );
}
