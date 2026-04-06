"use client";

import { motion } from "framer-motion";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  addReminder,
  deleteReminder,
  listReminders,
} from "@/lib/firestore-service";
import type { ReminderDoc } from "@/lib/types";

export default function RemindersPage() {
  const { user } = useAuth();
  const [items, setItems] = useState<ReminderDoc[]>([]);
  const [label, setLabel] = useState("");
  const [type, setType] = useState<ReminderDoc["type"]>("water");
  const [time, setTime] = useState("09:00");

  const load = useCallback(async () => {
    if (!user) return;
    const r = await listReminders(user.uid);
    setItems(r);
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  async function onAdd(e: FormEvent) {
    e.preventDefault();
    if (!user || !label.trim()) return;
    await addReminder(user.uid, {
      label: label.trim(),
      type,
      scheduledFor: time,
      done: false,
    });
    setLabel("");
    await load();
  }

  async function onDelete(id: string) {
    await deleteReminder(id);
    await load();
  }

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-3xl font-semibold text-white">Reminders</h1>
        <p className="mt-2 text-white/75">
          Tiny nudges — water, walks, rest — surfaced on your dashboard.
        </p>
      </header>

      <form onSubmit={onAdd} className="glass-card grid gap-4 p-6 md:grid-cols-2">
        <label className="md:col-span-2 text-sm text-white/80">
          Label
          <input
            className="mt-2 w-full rounded-xl border border-white/15 bg-black/25 px-3 py-2 text-white outline-none focus:ring-2 focus:ring-amber-200/50"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="Drink water"
          />
        </label>
        <label className="text-sm text-white/80">
          Type
          <select
            className="mt-2 w-full rounded-xl border border-white/15 bg-black/25 px-3 py-2 text-white"
            value={type}
            onChange={(e) => setType(e.target.value as ReminderDoc["type"])}
          >
            <option value="water">Water</option>
            <option value="walk">Walk</option>
            <option value="rest">Rest</option>
            <option value="custom">Custom</option>
          </select>
        </label>
        <label className="text-sm text-white/80">
          Time (local)
          <input
            type="time"
            className="mt-2 w-full rounded-xl border border-white/15 bg-black/25 px-3 py-2 text-white"
            value={time}
            onChange={(e) => setTime(e.target.value)}
          />
        </label>
        <button
          type="submit"
          className="md:col-span-2 rounded-xl bg-white py-3 font-semibold text-violet-900 hover:bg-amber-100"
        >
          Save reminder
        </button>
      </form>

      <section className="space-y-3">
        {items.length === 0 && (
          <p className="text-white/60">No reminders yet.</p>
        )}
        {items.map((r, i) => (
          <motion.div
            key={r.id}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.03 }}
            className="flex items-center justify-between gap-4 rounded-2xl border border-white/10 bg-black/20 px-4 py-3"
          >
            <div>
              <p className="font-medium text-white">{r.label}</p>
              <p className="text-xs text-white/55">
                {r.type} · {r.scheduledFor}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void onDelete(r.id)}
              className="text-xs text-amber-200 hover:underline"
            >
              Remove
            </button>
          </motion.div>
        ))}
      </section>
    </div>
  );
}
