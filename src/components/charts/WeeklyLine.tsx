"use client";

import {
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TwinHistoryPoint } from "@/lib/types";

export function WeeklyLine({ history }: { history: TwinHistoryPoint[] }) {
  const sorted = [...history].sort((a, b) => a.date.localeCompare(b.date));
  const last14 = sorted.slice(-14);
  const data = last14.map((h) => ({
    day: h.date.slice(5),
    score: h.wellnessScore,
  }));

  if (!data.length) {
    return (
      <p className="py-8 text-center text-sm text-white/60">
        Complete a check-in to see your trend line.
      </p>
    );
  }

  return (
    <div className="h-56 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <XAxis dataKey="day" stroke="#f5f3ff" fontSize={11} tickLine={false} />
          <YAxis
            domain={[0, 100]}
            stroke="#f5f3ff"
            fontSize={11}
            tickLine={false}
          />
          <Tooltip
            contentStyle={{
              background: "rgba(15,23,42,0.9)",
              border: "1px solid rgba(255,255,255,0.2)",
              borderRadius: 12,
            }}
          />
          <Line
            type="monotone"
            dataKey="score"
            stroke="#fde68a"
            strokeWidth={3}
            dot={{ r: 3, fill: "#fff" }}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
