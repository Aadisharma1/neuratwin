"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { FormEvent, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";

export default function LoginPage() {
  const { signInEmail, signUpEmail, user, loading, configured } = useAuth();
  const router = useRouter();
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!loading && user) {
      router.replace("/dashboard");
    }
  }, [user, loading, router]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!configured) {
      setError("Configure Firebase in .env.local first.");
      return;
    }
    setBusy(true);
    try {
      if (mode === "signup") {
        await signUpEmail(email, password, name || "Explorer");
      } else {
        await signInEmail(email, password);
      }
      router.replace("/dashboard");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center px-4 py-12 text-white">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass-card w-full max-w-md p-8"
      >
        <h1 className="text-2xl font-semibold">Welcome to NeuraTwin</h1>
        <p className="mt-2 text-sm text-white/75">
          {mode === "signin" ? "Sign in to your twin." : "Create your account."}
        </p>
        <form onSubmit={onSubmit} className="mt-8 space-y-4">
          {mode === "signup" && (
            <label className="block text-sm">
              <span className="text-white/80">Display name</span>
              <input
                className="mt-1 w-full rounded-xl border border-white/20 bg-black/20 px-3 py-2 outline-none ring-violet-300/50 focus:ring-2"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Alex"
              />
            </label>
          )}
          <label className="block text-sm">
            <span className="text-white/80">Email</span>
            <input
              type="email"
              required
              className="mt-1 w-full rounded-xl border border-white/20 bg-black/20 px-3 py-2 outline-none ring-violet-300/50 focus:ring-2"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
          <label className="block text-sm">
            <span className="text-white/80">Password</span>
            <input
              type="password"
              required
              minLength={6}
              className="mt-1 w-full rounded-xl border border-white/20 bg-black/20 px-3 py-2 outline-none ring-violet-300/50 focus:ring-2"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>
          {error && (
            <p className="text-sm text-amber-200">{error}</p>
          )}
          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-xl bg-white py-3 font-medium text-violet-900 shadow transition hover:bg-amber-100 disabled:opacity-60"
          >
            {busy ? "Please wait…" : mode === "signin" ? "Sign in" : "Create account"}
          </button>
        </form>
        <button
          type="button"
          className="mt-4 w-full text-center text-sm text-white/70 underline-offset-2 hover:underline"
          onClick={() => setMode(mode === "signin" ? "signup" : "signin")}
        >
          {mode === "signin"
            ? "Need an account? Sign up"
            : "Already have an account? Sign in"}
        </button>
        <Link
          href="/"
          className="mt-6 block text-center text-sm text-white/60 hover:text-white"
        >
          ← Back home
        </Link>
      </motion.div>
    </div>
  );
}
