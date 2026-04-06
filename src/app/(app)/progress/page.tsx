"use client";

import { motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import { getTwin, getUserProfile, listAchievements } from "@/lib/firestore-service";
import type { AchievementDoc, DigitalTwinState, UserProfile } from "@/lib/types";
import { DEMO_TWIN, DEMO_USER, DEMO_ACHIEVEMENTS } from "@/lib/demo-data";

const BADGES: Record<
  string,
  { title: string; desc: string; emoji: string; color: string }
> = {
  first_checkin: {
    title: "First Pulse",
    desc: "Started your wellness journey",
    emoji: "✨",
    color: "from-blue-400 to-cyan-400",
  },
  streak_7: {
    title: "Week Warrior",
    desc: "7-day consistency streak",
    emoji: "🔥",
    color: "from-orange-400 to-red-400",
  },
  hydration_hero: {
    title: "Hydration Hero",
    desc: "Mastered water intake tracking",
    emoji: "💧",
    color: "from-cyan-400 to-blue-400",
  },
  focus_master: {
    title: "Focus Master",
    desc: "Achieved peak concentration",
    emoji: "🎯",
    color: "from-purple-400 to-pink-400",
  },
  level_5: {
    title: "Twin Ascended",
    desc: "Reached Level 5 evolution",
    emoji: "🌿",
    color: "from-green-400 to-emerald-400",
  },
};

export default function ProgressPage() {
  const { user } = useAuth();
  const [twin, setTwin] = useState<DigitalTwinState | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [achievements, setAchievements] = useState<AchievementDoc[]>([]);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    if (!user) {
      setTwin(DEMO_TWIN);
      setProfile(DEMO_USER);
      setAchievements(DEMO_ACHIEVEMENTS);
      setLoading(false);
      return;
    }
    const [t, p, a] = await Promise.all([
      getTwin(user.uid),
      getUserProfile(user.uid),
      listAchievements(user.uid),
    ]);
    setTwin(t || DEMO_TWIN);
    setProfile(p || DEMO_USER);
    setAchievements(a);
    setLoading(false);
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[50vh]">
        <div className="text-center">
          <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-white/20 border-t-white"></div>
          <p className="mt-4 text-white/70">Loading progress…</p>
        </div>
      </div>
    );
  }

  const unlocked = new Set(achievements.map((x) => x.type));
  const totalBadges = Object.keys(BADGES).length;
  const unlockedCount = achievements.length;
  const progressPercent = Math.round((unlockedCount / totalBadges) * 100);

  return (
    <div className="space-y-8">
      <header>
        <motion.h1
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-3xl font-bold text-white md:text-4xl"
        >
          Progress & Achievements
        </motion.h1>
        <p className="mt-2 text-lg text-white/75">
          Track your journey with streaks, badges, and twin evolution
        </p>
      </header>

      <div className="grid gap-6 md:grid-cols-3">
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card p-6 relative overflow-hidden"
        >
          <div className="absolute top-0 right-0 w-32 h-32 bg-gradient-to-br from-orange-400/20 to-red-400/20 rounded-full blur-3xl"></div>
          <p className="text-sm font-semibold uppercase tracking-wide text-white/65">Check-in Streak</p>
          <p className="mt-3 text-5xl font-bold bg-gradient-to-br from-orange-300 to-red-300 bg-clip-text text-transparent">
            {profile?.streak ?? 0}
          </p>
          <p className="mt-1 text-sm text-white/60">days in a row 🔥</p>
          <div className="mt-4 h-2 bg-white/10 rounded-full overflow-hidden">
            <div 
              className="h-full bg-gradient-to-r from-orange-400 to-red-400 transition-all duration-500"
              style={{ width: `${Math.min(100, ((profile?.streak ?? 0) / 30) * 100)}%` }}
            ></div>
          </div>
          <p className="mt-2 text-xs text-white/50">Next milestone: 30 days</p>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="glass-card p-6 relative overflow-hidden"
        >
          <div className="absolute top-0 right-0 w-32 h-32 bg-gradient-to-br from-purple-400/20 to-pink-400/20 rounded-full blur-3xl"></div>
          <p className="text-sm font-semibold uppercase tracking-wide text-white/65">Twin Level</p>
          <p className="mt-3 text-5xl font-bold bg-gradient-to-br from-purple-300 to-pink-300 bg-clip-text text-transparent">
            {twin?.level ?? profile?.twinLevel ?? 1}
          </p>
          <p className="mt-1 text-sm text-white/60">evolves with you 🌱</p>
          <div className="mt-4 flex gap-1">
            {Array.from({ length: 5 }).map((_, i) => (
              <div
                key={i}
                className={`h-2 flex-1 rounded-full transition-all ${
                  i < (twin?.level ?? 1)
                    ? "bg-gradient-to-r from-purple-400 to-pink-400"
                    : "bg-white/10"
                }`}
              ></div>
            ))}
          </div>
          <p className="mt-2 text-xs text-white/50">Max level: 5</p>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="glass-card p-6 relative overflow-hidden"
        >
          <div className="absolute top-0 right-0 w-32 h-32 bg-gradient-to-br from-green-400/20 to-emerald-400/20 rounded-full blur-3xl"></div>
          <p className="text-sm font-semibold uppercase tracking-wide text-white/65">Total Check-ins</p>
          <p className="mt-3 text-5xl font-bold bg-gradient-to-br from-green-300 to-emerald-300 bg-clip-text text-transparent">
            {profile?.totalCheckIns ?? 0}
          </p>
          <p className="mt-1 text-sm text-white/60">signals captured 📊</p>
          <div className="mt-4 grid grid-cols-7 gap-1">
            {Array.from({ length: 14 }).map((_, i) => (
              <div
                key={i}
                className={`h-1.5 rounded-sm ${
                  i < Math.min(14, Math.floor((profile?.totalCheckIns ?? 0) / 10))
                    ? "bg-gradient-to-r from-green-400 to-emerald-400"
                    : "bg-white/10"
                }`}
              ></div>
            ))}
          </div>
          <p className="mt-2 text-xs text-white/50">Building your data history</p>
        </motion.div>
      </div>

      <section className="glass-card p-6">
        <div className="flex items-center justify-between mb-6">
          <div>
            <h2 className="text-2xl font-bold text-white">Achievements</h2>
            <p className="text-sm text-white/60 mt-1">
              {unlockedCount} of {totalBadges} unlocked ({progressPercent}%)
            </p>
          </div>
          <div className="text-right">
            <div className="text-3xl font-bold text-amber-200">{unlockedCount}/{totalBadges}</div>
            <div className="text-xs text-white/50">Badges</div>
          </div>
        </div>

        <div className="mb-6 h-3 bg-white/10 rounded-full overflow-hidden">
          <div 
            className="h-full bg-gradient-to-r from-amber-400 via-orange-400 to-pink-400 transition-all duration-500"
            style={{ width: `${progressPercent}%` }}
          ></div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(BADGES).map(([key, meta], idx) => {
            const on = unlocked.has(key as AchievementDoc["type"]);
            return (
              <motion.div
                key={key}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: idx * 0.05 }}
                className={`rounded-2xl border p-5 relative overflow-hidden transition-all ${
                  on
                    ? "border-amber-200/40 bg-gradient-to-br from-amber-400/10 to-orange-400/10 shadow-lg"
                    : "border-white/10 bg-black/20 opacity-50 grayscale"
                }`}
              >
                {on && (
                  <div className={`absolute top-0 right-0 w-24 h-24 bg-gradient-to-br ${meta.color} opacity-20 rounded-full blur-2xl`}></div>
                )}
                <div className="relative">
                  <div className="text-4xl mb-3">{meta.emoji}</div>
                  <p className="font-bold text-white text-lg">{meta.title}</p>
                  <p className="text-sm text-white/70 mt-1">{meta.desc}</p>
                  <div className="mt-4 flex items-center gap-2">
                    {on ? (
                      <>
                        <div className="h-2 w-2 rounded-full bg-green-400 animate-pulse"></div>
                        <p className="text-xs font-semibold uppercase tracking-wide text-green-300">
                          Unlocked
                        </p>
                      </>
                    ) : (
                      <>
                        <div className="h-2 w-2 rounded-full bg-white/30"></div>
                        <p className="text-xs font-semibold uppercase tracking-wide text-white/40">
                          Locked
                        </p>
                      </>
                    )}
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>
      </section>

      <section className="glass-card p-6">
        <h2 className="text-2xl font-bold text-white mb-4">Journey Stats</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl bg-white/5 p-4 border border-white/10">
            <div className="text-2xl mb-2">📅</div>
            <div className="text-2xl font-bold text-white">
              {Math.floor((Date.now() - (profile?.createdAt ?? Date.now())) / (1000 * 60 * 60 * 24))}
            </div>
            <div className="text-xs text-white/60 mt-1">Days since start</div>
          </div>
          <div className="rounded-xl bg-white/5 p-4 border border-white/10">
            <div className="text-2xl mb-2">📈</div>
            <div className="text-2xl font-bold text-white">
              {twin?.wellnessScore ?? 0}
            </div>
            <div className="text-xs text-white/60 mt-1">Current wellness</div>
          </div>
          <div className="rounded-xl bg-white/5 p-4 border border-white/10">
            <div className="text-2xl mb-2">🎯</div>
            <div className="text-2xl font-bold text-white">
              {Math.round((twin?.consistency ?? 0) * 100)}%
            </div>
            <div className="text-xs text-white/60 mt-1">Consistency score</div>
          </div>
          <div className="rounded-xl bg-white/5 p-4 border border-white/10">
            <div className="text-2xl mb-2">🧠</div>
            <div className="text-2xl font-bold text-white truncate text-sm">
              {twin?.archetype ?? "Explorer"}
            </div>
            <div className="text-xs text-white/60 mt-1">Current archetype</div>
          </div>
        </div>
      </section>
    </div>
  );
}
