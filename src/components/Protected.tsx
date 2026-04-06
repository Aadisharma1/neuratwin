"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { useAuth } from "@/context/AuthContext";

export function Protected({
  children,
}: {
  children: React.ReactNode;
}) {
  const { user, loading, configured } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && configured && !user) {
      router.replace("/login");
    }
  }, [user, loading, configured, router]);

  if (!configured) {
    return (
      <div className="mx-auto max-w-lg rounded-2xl border border-white/20 bg-black/30 p-8 text-center text-white">
        <p className="text-lg font-medium">Firebase not configured</p>
        <p className="mt-2 text-sm text-white/70">
          Add your keys to <code className="rounded bg-white/10 px-1">.env.local</code>{" "}
          (see SETUP.md), then restart <code className="rounded bg-white/10 px-1">npm run dev</code>.
        </p>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center text-white/80">
        <LoadingDots />
      </div>
    );
  }

  if (!user) {
    return null;
  }

  return <>{children}</>;
}

function LoadingDots() {
  return (
    <div className="flex gap-2">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-3 w-3 animate-bounce rounded-full bg-white/70"
          style={{ animationDelay: `${i * 120}ms` }}
        />
      ))}
    </div>
  );
}
