"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { useAuth } from "@/context/AuthContext";

const nav = [
  { href: "/dashboard", label: "Dashboard", emoji: "🏠" },
  { href: "/check-in", label: "Check-in", emoji: "✅" },
  { href: "/insights", label: "Insights", emoji: "🧠" },
  { href: "/progress", label: "Progress", emoji: "🎯" },
  { href: "/community", label: "Community", emoji: "🤝" },
  { href: "/aura", label: "Aura AI", emoji: "💬" },
  { href: "/reminders", label: "Reminders", emoji: "⏰" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { user, logout } = useAuth();

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="border-b border-white/10 bg-gradient-to-b from-white/10 to-white/5 px-4 py-4 backdrop-blur-xl md:w-64 md:border-b-0 md:border-r md:py-8">
        <div className="mb-8 flex items-center gap-3 px-2">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-400 to-pink-400 text-xl shadow-lg">
            🧠
          </div>
          <div className="flex flex-col">
            <span className="text-xl font-bold tracking-tight text-white">
              NeuraTwin
            </span>
            <span className="text-xs text-white/60">Wellness AI</span>
          </div>
        </div>
        <nav className="flex flex-row flex-wrap gap-2 md:flex-col md:gap-1.5">
          {nav.map((item) => {
            const active = pathname === item.href;
            return (
              <Link key={item.href} href={item.href}>
                <motion.span
                  whileHover={{ x: 4 }}
                  whileTap={{ scale: 0.98 }}
                  className={`flex items-center gap-3 rounded-xl px-4 py-3 text-sm font-medium transition ${
                    active
                      ? "bg-white/20 text-white shadow-lg"
                      : "text-white/75 hover:bg-white/10 hover:text-white"
                  }`}
                >
                  <span className="text-lg">{item.emoji}</span>
                  <span>{item.label}</span>
                </motion.span>
              </Link>
            );
          })}
        </nav>
        <div className="mt-8 hidden rounded-xl border border-white/10 bg-white/5 p-4 md:block">
          <p className="text-xs text-white/50 mb-1">Signed in as</p>
          <p className="truncate text-sm text-white/90 font-medium">{user?.displayName || user?.email}</p>
          <button
            type="button"
            onClick={() => logout()}
            className="mt-3 w-full rounded-lg border border-white/20 bg-white/5 px-3 py-2 text-sm text-white/80 transition hover:bg-white/10 hover:text-white"
          >
            Sign out
          </button>
        </div>
      </aside>
      <main className="flex-1 overflow-x-hidden bg-black/10 px-4 py-6 md:px-10 md:py-10">
        {children}
      </main>
      <div className="flex items-center justify-between border-t border-white/10 bg-black/30 px-4 py-3 text-xs text-white/70 backdrop-blur-xl md:hidden">
        <span className="truncate font-medium">{user?.displayName || user?.email}</span>
        <button
          type="button"
          onClick={() => logout()}
          className="rounded-lg border border-white/20 bg-white/10 px-3 py-1.5 text-white/90 transition hover:bg-white/20"
        >
          Sign out
        </button>
      </div>
    </div>
  );
}
