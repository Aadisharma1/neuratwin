"use client";

import { motion } from "framer-motion";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { CheckInForm } from "@/components/CheckInForm";
import { useAuth } from "@/context/AuthContext";
import { submitCheckIn } from "@/lib/firestore-service";
import type { CheckInInput } from "@/lib/types";

export default function CheckInPage() {
  const { user } = useAuth();
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function handleSubmit(values: CheckInInput) {
    if (!user) return;
    setBusy(true);
    setMsg(null);
    try {
      const { twin } = await submitCheckIn(user.uid, values);
      setMsg(
        `Twin updated — wellness at ${Math.round(twin.wellnessScore)} and archetype “${twin.archetype}”.`
      );
      setTimeout(() => router.push("/dashboard"), 900);
    } catch (e: unknown) {
      setMsg(e instanceof Error ? e.message : "Could not save check-in");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-xl space-y-6">
      <header>
        <motion.h1
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-3xl font-semibold text-white"
        >
          Check in with yourself
        </motion.h1>
        <p className="mt-2 text-white/75">
          Seven sliders. One honest snapshot. Your twin evolves gently over time.
        </p>
      </header>
      <CheckInForm onSubmit={handleSubmit} busy={busy} />
      {msg && (
        <p className="text-center text-sm text-amber-100">{msg}</p>
      )}
    </div>
  );
}
