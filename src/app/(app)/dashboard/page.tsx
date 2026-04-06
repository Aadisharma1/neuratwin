"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { TraitsBars } from "@/components/charts/TraitsBars";
import { WeeklyLine } from "@/components/charts/WeeklyLine";
import { useAuth } from "@/context/AuthContext";
import { timeGreeting } from "@/lib/greeting";
import {
  getCheckInMap,
  getTwin,
  getUserProfile,
  listReminders,
} from "@/lib/firestore-service";
import {
  analyzeTrends,
  buildWeeklyReport,
  extractTraits,
  generateFeedback,
} from "@/lib/twin-engine";
import type {
  CheckInInput,
  DigitalTwinState,
  ReminderDoc,
  UserProfile,
} from "@/lib/types";
import { DEMO_TWIN, DEMO_USER, DEMO_CHECKIN_MAP, DEMO_REMINDERS } from "@/lib/demo-data";

export default function DashboardPage() {
  const { user } = useAuth();
  const [twin, setTwin] = useState<DigitalTwinState | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [reminders, setReminders] = useState<ReminderDoc[]>([]);
  const [checkinMap, setCheckinMap] = useState<Record<string, CheckInInput>>({});
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    if (!user) {
      setTwin(DEMO_TWIN);
      setProfile(DEMO_USER);
      setReminders(DEMO_REMINDERS);
      setCheckinMap(DEMO_CHECKIN_MAP);
      setLoading(false);
      return;
    }
    setLoading(true);
    const [t, p, r, cm] = await Promise.all([
      getTwin(user.uid),
      getUserProfile(user.uid),
      listReminders(user.uid),
      getCheckInMap(user.uid),
    ]);
    setTwin(t || DEMO_TWIN);
    setProfile(p || DEMO_USER);
    setReminders(r.slice(0, 4));
    setCheckinMap(cm);
    setLoading(false);
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  const displayName = user
    ? (user.displayName || user.email?.split("@")[0] || "friend")
    : DEMO_USER.displayName;

  const trends = twin ? analyzeTrends(twin.history) : null;

  const today = new Date().toISOString().slice(0, 10);
  const todayInput = checkinMap[today];
  const traits = todayInput ? extractTraits(todayInput) : [];

  const feedback =
    twin && trends
      ? generateFeedback(twin, trends, traits, profile?.streak ?? 0)
      : [];

  const weekly =
    twin && twin.history.length
      ? buildWeeklyReport(twin.history, checkinMap)
      : null;

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[50vh]">
        <div className="text-center">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-white/20 border-t-white"></div>
          <p className="mt-4 text-white/70">Loading your twin…</p>
        </div>
      </div>
    );
  }

  const twinSafe: DigitalTwinState = twin || DEMO_TWIN;

  return (
    <div className="space-y-8">
      {!user && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card border-amber-400/30 bg-amber-400/10 p-4 text-center"
        >
          <p className="text-amber-100">
            👋 Viewing demo data.{" "}
            <Link href="/login" className="font-semibold underline">
              Sign in
            </Link>{" "}
            to track your own wellness journey!
          </p>
        </motion.div>
      )}

      <header>
        <motion.h1
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-3xl font-bold text-white md:text-4xl"
        >
          {timeGreeting(displayName)}
        </motion.h1>
        <p className="mt-2 max-w-2xl text-lg text-white/80">
          Your digital twin snapshot — built from daily signals, not diagnoses.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-3">
        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card p-6 lg:col-span-2"
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className="text-sm text-white/65">Digital Twin Status</p>
              <h2 className="text-3xl font-bold text-white">
                {twinSafe.archetype}
              </h2>
              <p className="mt-2 text-sm text-white/70">
                Level {twinSafe.level} · Wellness {Math.round(twinSafe.wellnessScore)}/100
              </p>
            </div>
            <div
              className={`rounded-full px-5 py-2.5 text-sm font-semibold shadow-lg ${
                twinSafe.burnoutRisk === "HIGH"
                  ? "bg-rose-500/30 text-rose-100 ring-2 ring-rose-400/50"
                  : twinSafe.burnoutRisk === "MEDIUM"
                    ? "bg-amber-400/25 text-amber-50 ring-2 ring-amber-400/50"
                    : "bg-emerald-400/20 text-emerald-50 ring-2 ring-emerald-400/50"
              }`}
            >
              Burnout: {twinSafe.burnoutRisk}
            </div>
          </div>
          <div className="mt-6 grid gap-6 md:grid-cols-2">
            <TraitsBars twin={twinSafe} />
            <WeeklyLine history={twinSafe.history} />
          </div>
        </motion.section>

        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="glass-card flex flex-col gap-4 p-6"
        >
          <p className="text-sm font-semibold uppercase tracking-wide text-white/80">Today's Score</p>
          <div className="text-6xl font-bold bg-gradient-to-br from-amber-200 to-pink-200 bg-clip-text text-transparent">
            {Math.round(twinSafe.wellnessScore)}
          </div>
          <p className="text-sm text-white/65">Wellness score</p>
          <div className="mt-2 rounded-xl bg-white/5 p-3">
            <p className="text-sm text-white/75">
              Streak:{" "}
              <span className="font-bold text-white text-lg">
                {profile?.streak ?? 0} days 🔥
              </span>
            </p>
          </div>
          <Link
            href="/check-in"
            className="mt-auto inline-flex justify-center rounded-xl bg-gradient-to-r from-violet-500 to-pink-500 py-3.5 text-center text-sm font-bold text-white shadow-lg transition hover:scale-105"
          >
            Log Today's Check-in
          </Link>
        </motion.section>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="glass-card p-6">
          <h3 className="text-xl font-bold text-white flex items-center gap-2">
            <span>💡</span> Quick Insights
          </h3>
          <ul className="mt-4 space-y-3 text-sm text-white/85">
            {feedback.length ? (
              feedback.map((line, idx) => (
                <motion.li
                  key={line}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: idx * 0.1 }}
                  className="rounded-xl bg-white/10 px-4 py-3 border border-white/10"
                >
                  {line}
                </motion.li>
              ))
            ) : (
              <li className="text-white/60">
                Complete a check-in to unlock personalized insights.
              </li>
            )}
          </ul>
        </section>

        <section className="glass-card p-6">
          <h3 className="text-xl font-bold text-white flex items-center gap-2">
            <span>📊</span> Weekly Pulse
          </h3>
          {weekly ? (
            <ul className="mt-4 space-y-3 text-sm text-white/85">
              {weekly.summaryLines.map((l, idx) => (
                <motion.li
                  key={l}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: idx * 0.1 }}
                  className="flex items-start gap-2"
                >
                  <span className="text-amber-300 mt-0.5">•</span>
                  <span>{l}</span>
                </motion.li>
              ))}
            </ul>
          ) : (
            <p className="mt-4 text-sm text-white/60">
              A few more days of history will unlock your auto summary.
            </p>
          )}
          {trends && (
            <p className="mt-4 rounded-lg bg-white/5 p-3 text-sm text-white/75 border border-white/10">{trends.message}</p>
          )}
        </section>
      </div>

      <section className="glass-card p-6">
        <div className="flex items-center justify-between gap-4">
          <h3 className="text-xl font-bold text-white flex items-center gap-2">
            <span>⏰</span> Reminders
          </h3>
          <Link href="/reminders" className="text-sm font-semibold text-amber-200 hover:text-amber-100 transition">
            Manage →
          </Link>
        </div>
        {reminders.length === 0 ? (
          <p className="mt-3 text-sm text-white/60">
            No reminders yet — add water, walks, or rest breaks.
          </p>
        ) : (
          <ul className="mt-4 grid gap-3 sm:grid-cols-2">
            {reminders.map((r, idx) => (
              <motion.li
                key={r.id}
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: idx * 0.05 }}
                className="rounded-xl border border-white/20 bg-gradient-to-br from-white/10 to-white/5 px-4 py-3 text-sm shadow-lg"
              >
                <span className="font-semibold text-white">{r.label}</span>
                <span className="ml-2 text-white/60">{r.scheduledFor}</span>
              </motion.li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
