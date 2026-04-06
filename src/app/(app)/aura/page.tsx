"use client";

import { motion, AnimatePresence } from "framer-motion";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import { getAuraFlow, replyForChoice, type AuraStep } from "@/lib/aura-chat";
import { getCheckInMap, getTwin } from "@/lib/firestore-service";
import { detectBurnout, extractTraits } from "@/lib/twin-engine";
import type { BurnoutRisk, DigitalTwinState } from "@/lib/types";

export default function AuraPage() {
  const { user } = useAuth();
  const [twin, setTwin] = useState<DigitalTwinState | null>(null);
  const [burnout, setBurnout] = useState<BurnoutRisk>("LOW");
  const [stepIndex, setStepIndex] = useState(0);
  const [log, setLog] = useState<{ q: string; a: string }[]>([]);

  const load = useCallback(async () => {
    if (!user) return;
    const [t, map] = await Promise.all([getTwin(user.uid), getCheckInMap(user.uid)]);
    setTwin(t);
    const today = new Date().toISOString().slice(0, 10);
    const last = map[today];
    if (last) {
      const traits = extractTraits(last);
      setBurnout(detectBurnout(last, traits));
    } else {
      setBurnout(t?.burnoutRisk ?? "LOW");
    }
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  const moodBand = useMemo(() => {
    const w = twin?.wellnessScore ?? 60;
    if (w < 45) return "low" as const;
    if (w < 70) return "mid" as const;
    return "high" as const;
  }, [twin]);

  const flow: AuraStep[] = useMemo(
    () => getAuraFlow(moodBand, burnout),
    [moodBand, burnout]
  );

  const step = flow[stepIndex];

  function choose(optionId: string, optionLabel: string) {
    if (!step || step.kind !== "question") return;
    const extra = replyForChoice(step.id, optionId, burnout);
    setLog((prev) => [
      ...prev,
      { q: step.text, a: optionLabel },
      ...(extra ? [{ q: "Aura", a: extra }] : []),
    ]);
    setStepIndex((i) => Math.min(i + 1, flow.length - 1));
  }

  function restart() {
    setStepIndex(0);
    setLog([]);
  }

  return (
    <div className="mx-auto max-w-lg space-y-6">
      <header>
        <h1 className="text-3xl font-semibold text-white">Aura</h1>
        <p className="mt-2 text-white/75">
          Structured prompts — multiple choice, adaptive tone based on your twin.
        </p>
      </header>

      <div className="glass-card min-h-[420px] p-6">
        <AnimatePresence mode="wait">
          {step && (
            <motion.div
              key={step.id + stepIndex}
              initial={{ opacity: 0, x: 12 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -12 }}
              className="space-y-4"
            >
              {step.kind === "question" ? (
                <>
                  <p className="text-lg text-white/95">{step.text}</p>
                  <div className="grid gap-2">
                    {step.options.map((o) => (
                      <button
                        key={o.id}
                        type="button"
                        onClick={() => choose(o.id, o.label)}
                        className="rounded-xl border border-white/15 bg-white/5 px-4 py-3 text-left text-sm text-white hover:bg-white/12"
                      >
                        {o.label}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-lg text-white/95">{step.text}</p>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {step?.kind === "result" && (
          <button
            type="button"
            onClick={restart}
            className="mt-8 w-full rounded-xl bg-white py-3 text-sm font-semibold text-violet-900 hover:bg-amber-100"
          >
            Start again
          </button>
        )}

        {log.length > 0 && (
          <div className="mt-8 space-y-2 border-t border-white/10 pt-4 text-xs text-white/65">
            {log.map((l, idx) => (
              <p key={`${l.q}-${idx}`}>
                <span className="text-white/45">{l.q}</span> → {l.a}
              </p>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
