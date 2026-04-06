"use client";

import { motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  getCheckInMap,
  getTwin,
  seedSampleTwin,
} from "@/lib/firestore-service";
import {
  analyzeTrends,
  buildWeeklyReport,
  detectBurnout,
  extractTraits,
} from "@/lib/twin-engine";
import type { CheckInInput, DigitalTwinState } from "@/lib/types";
import { DEMO_TWIN, DEMO_CHECKIN_MAP } from "@/lib/demo-data";
import Link from "next/link";

const ARCHETYPE_INFO: Record<string, { desc: string; icon: string; color: string }> = {
  "Focused Achiever": {
    desc: "High focus and consistency. You're building sustainable wellness habits with strong mental clarity.",
    icon: "🎯",
    color: "from-purple-400 to-pink-400",
  },
  "Balanced Explorer": {
    desc: "Healthy equilibrium across metrics. You're maintaining steady wellness patterns with room to grow.",
    icon: "⚖️",
    color: "from-blue-400 to-cyan-400",
  },
  "Inconsistent Sprinter": {
    desc: "Variable patterns with high variance. Consider building more consistent daily routines.",
    icon: "⚡",
    color: "from-orange-400 to-red-400",
  },
  "Burnout Risk": {
    desc: "High stress and low energy detected. Prioritize rest, reduce screen time, and seek support.",
    icon: "⚠️",
    color: "from-red-400 to-rose-400",
  },
};

export default function InsightsPage() {
  const { user } = useAuth();
  const [twin, setTwin] = useState<DigitalTwinState | null>(null);
  const [map, setMap] = useState<Record<string, CheckInInput>>({});
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    if (!user) {
      setTwin(DEMO_TWIN);
      setMap(DEMO_CHECKIN_MAP);
      setLoading(false);
      return;
    }
    setLoading(true);
    const [t, m] = await Promise.all([getTwin(user.uid), getCheckInMap(user.uid)]);
    setTwin(t || DEMO_TWIN);
    setMap(m);
    setLoading(false);
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  const trends = twin ? analyzeTrends(twin.history) : null;
  const weekly = twin ? buildWeeklyReport(twin.history, map) : null;

  const today = new Date().toISOString().slice(0, 10);
  const input = map[today];
  const traits = input ? extractTraits(input) : [];
  const burnout = input ? detectBurnout(input, traits) : "LOW";

  async function loadDemo() {
    if (!user) return;
    await seedSampleTwin(user.uid);
    await load();
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[50vh]">
        <div className="text-center">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-white/20 border-t-white"></div>
          <p className="mt-4 text-white/70">Analyzing patterns…</p>
        </div>
      </div>
    );
  }

  const archetypeInfo = ARCHETYPE_INFO[twin?.archetype ?? "Balanced Explorer"] || ARCHETYPE_INFO["Balanced Explorer"];

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <motion.h1
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-3xl font-bold text-white md:text-4xl"
          >
            AI-Powered Insights
          </motion.h1>
          <p className="mt-2 max-w-2xl text-lg text-white/75">
            Deep pattern analysis, behavioral archetypes, and personalized wellness intelligence
          </p>
        </div>
        {user && (
          <button
            type="button"
            onClick={() => void loadDemo()}
            className="self-start rounded-xl border border-white/25 bg-white/10 px-5 py-2.5 text-sm font-semibold text-white hover:bg-white/15 transition"
          >
            Load Demo Data
          </button>
        )}
      </header>

      {!user && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card border-purple-400/30 bg-purple-400/10 p-4 text-center"
        >
          <p className="text-purple-100">
            🧠 Viewing AI insights from demo data.{" "}
            <Link href="/login" className="font-semibold underline">
              Sign in
            </Link>{" "}
            for personalized analysis!
          </p>
        </motion.div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card p-6 relative overflow-hidden"
        >
          <div className={`absolute top-0 right-0 w-40 h-40 bg-gradient-to-br ${archetypeInfo.color} opacity-20 rounded-full blur-3xl`}></div>
          <div className="relative">
            <h2 className="text-2xl font-bold text-white flex items-center gap-3">
              <span className="text-4xl">{archetypeInfo.icon}</span>
              Behavioral Archetype
            </h2>
            <p className="mt-4 text-3xl font-bold bg-gradient-to-br from-amber-200 to-pink-200 bg-clip-text text-transparent">
              {twin?.archetype ?? "Balanced Explorer"}
            </p>
            <p className="mt-3 text-sm text-white/80 leading-relaxed">
              {archetypeInfo.desc}
            </p>
            <div className="mt-6 grid grid-cols-3 gap-3">
              <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                <div className="text-xs text-white/60 mb-1">Energy</div>
                <div className="text-lg font-bold text-white">{Math.round((twin?.energy ?? 0) * 100)}%</div>
              </div>
              <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                <div className="text-xs text-white/60 mb-1">Focus</div>
                <div className="text-lg font-bold text-white">{Math.round((twin?.focus ?? 0) * 100)}%</div>
              </div>
              <div className="rounded-lg bg-white/5 p-3 border border-white/10">
                <div className="text-xs text-white/60 mb-1">Stress</div>
                <div className="text-lg font-bold text-white">{Math.round((twin?.stress ?? 0) * 100)}%</div>
              </div>
            </div>
          </div>
        </motion.section>

        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="glass-card p-6 relative overflow-hidden"
        >
          <div className={`absolute top-0 right-0 w-40 h-40 bg-gradient-to-br ${
            burnout === "HIGH" ? "from-red-400 to-rose-400" :
            burnout === "MEDIUM" ? "from-orange-400 to-amber-400" :
            "from-green-400 to-emerald-400"
          } opacity-20 rounded-full blur-3xl`}></div>
          <div className="relative">
            <h2 className="text-2xl font-bold text-white flex items-center gap-3">
              <span className="text-4xl">🔍</span>
              Burnout Analysis
            </h2>
            <div className="mt-4 flex items-center gap-3">
              <div className={`text-4xl font-bold ${
                burnout === "HIGH" ? "text-red-300" :
                burnout === "MEDIUM" ? "text-amber-300" :
                "text-green-300"
              }`}>
                {burnout}
              </div>
              <div className={`px-4 py-2 rounded-full text-sm font-semibold ${
                burnout === "HIGH" ? "bg-red-500/20 text-red-200 ring-2 ring-red-400/50" :
                burnout === "MEDIUM" ? "bg-amber-500/20 text-amber-200 ring-2 ring-amber-400/50" :
                "bg-green-500/20 text-green-200 ring-2 ring-green-400/50"
              }`}>
                Risk Level
              </div>
            </div>
            <p className="mt-4 text-sm text-white/80">
              {input
                ? "Analysis based on your sleep quality, mood patterns, and screen time exposure."
                : "Complete a check-in to get real-time burnout risk assessment."}
            </p>
            <ul className="mt-4 space-y-2 text-sm text-white/75">
              <li className="flex items-start gap-2">
                <span className="text-amber-300 mt-0.5">•</span>
                <span>AI-powered pattern detection across 7 wellness metrics</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-amber-300 mt-0.5">•</span>
                <span>Early warning system for stress accumulation</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-amber-300 mt-0.5">•</span>
                <span>Supportive guidance, not medical diagnosis</span>
              </li>
            </ul>
          </div>
        </motion.section>
      </div>

      <section className="glass-card p-6">
        <h2 className="text-2xl font-bold text-white flex items-center gap-3 mb-6">
          <span className="text-3xl">📊</span>
          Weekly Intelligence Report
        </h2>
        {weekly ? (
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-3">
              <div className="rounded-xl bg-gradient-to-br from-blue-500/10 to-cyan-500/10 p-4 border border-blue-400/20">
                <div className="text-xs text-blue-200 mb-1">Mood Change</div>
                <div className="text-2xl font-bold text-blue-100">
                  {weekly.moodChangePct > 0 ? "+" : ""}{weekly.moodChangePct}%
                </div>
              </div>
              <div className="rounded-xl bg-gradient-to-br from-purple-500/10 to-pink-500/10 p-4 border border-purple-400/20">
                <div className="text-xs text-purple-200 mb-1">Best Day</div>
                <div className="text-2xl font-bold text-purple-100">{weekly.bestDay}</div>
              </div>
              <div className="rounded-xl bg-gradient-to-br from-amber-500/10 to-orange-500/10 p-4 border border-amber-400/20">
                <div className="text-xs text-amber-200 mb-1">Avg Wellness</div>
                <div className="text-2xl font-bold text-amber-100">{weekly.wellnessAvg}/100</div>
              </div>
            </div>
            <ul className="space-y-3 text-sm text-white/85">
              {weekly.summaryLines.map((l, idx) => (
                <motion.li
                  key={l}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: idx * 0.1 }}
                  className="flex items-start gap-3 rounded-xl bg-white/5 p-4 border border-white/10"
                >
                  <span className="text-xl">💡</span>
                  <span>{l}</span>
                </motion.li>
              ))}
            </ul>
          </div>
        ) : (
          <p className="text-sm text-white/65">
            Building your intelligence report… Check back after a few more daily check-ins.
          </p>
        )}
        {trends && (
          <div className="mt-4 rounded-xl bg-gradient-to-r from-violet-500/10 to-pink-500/10 p-4 border border-violet-400/20">
            <p className="text-sm text-white/90 font-medium">{trends.message}</p>
          </div>
        )}
      </section>

      <section className="glass-card p-6">
        <h2 className="text-2xl font-bold text-white flex items-center gap-3 mb-4">
          <span className="text-3xl">🏷️</span>
          Active Trait Tags
        </h2>
        {traits.length ? (
          <div className="flex flex-wrap gap-3">
            {traits.map((t, idx) => (
              <motion.span
                key={t}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: idx * 0.05 }}
                className="rounded-full bg-gradient-to-r from-violet-500/20 to-pink-500/20 border border-violet-400/30 px-5 py-2.5 text-sm font-semibold uppercase tracking-wide text-white shadow-lg"
              >
                {t}
              </motion.span>
            ))}
          </div>
        ) : (
          <p className="text-sm text-white/65">No check-in logged today. Traits will appear after your next entry.</p>
        )}
      </section>

      <section className="glass-card p-6">
        <h2 className="text-2xl font-bold text-white flex items-center gap-3 mb-4">
          <span className="text-3xl">💡</span>
          Personalized Recommendations
        </h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="rounded-xl bg-white/5 p-5 border border-white/10">
            <div className="text-2xl mb-3">💧</div>
            <h3 className="font-bold text-white mb-2">Hydration Stacking</h3>
            <p className="text-sm text-white/75">
              Link water intake to existing habits: after coffee, before meetings, or with meals.
            </p>
          </div>
          <div className="rounded-xl bg-white/5 p-5 border border-white/10">
            <div className="text-2xl mb-3">👁️</div>
            <h3 className="font-bold text-white mb-2">Screen Break Protocol</h3>
            <p className="text-sm text-white/75">
              Every 50 minutes, look at something 20 feet away for 20 seconds. Reduces eye strain.
            </p>
          </div>
          <div className="rounded-xl bg-white/5 p-5 border border-white/10">
            <div className="text-2xl mb-3">😴</div>
            <h3 className="font-bold text-white mb-2">Sleep Anchor</h3>
            <p className="text-sm text-white/75">
              Protect one non-negotiable sleep window this week. Consistency beats perfection.
            </p>
          </div>
          <div className="rounded-xl bg-white/5 p-5 border border-white/10">
            <div className="text-2xl mb-3">🚶</div>
            <h3 className="font-bold text-white mb-2">Movement Micro-Doses</h3>
            <p className="text-sm text-white/75">
              5-minute walks between tasks boost focus more than 30-minute sessions once daily.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
