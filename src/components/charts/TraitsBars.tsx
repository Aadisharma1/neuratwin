"use client";

import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DigitalTwinState } from "@/lib/types";

export function TraitsBars({ twin }: { twin: DigitalTwinState }) {
  const data = [
    { name: "Energy", v: Math.round(twin.energy * 100) },
    { name: "Calm", v: Math.round((1 - twin.stress) * 100) },
    { name: "Focus", v: Math.round(twin.focus * 100) },
    { name: "Rhythm", v: Math.round(twin.consistency * 100) },
  ];

  return (
    <div className="h-52 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 8 }}>
          <XAxis type="number" domain={[0, 100]} hide />
          <YAxis
            type="category"
            dataKey="name"
            width={64}
            stroke="#ede9fe"
            fontSize={11}
          />
          <Tooltip
            cursor={{ fill: "rgba(255,255,255,0.06)" }}
            contentStyle={{
              background: "rgba(15,23,42,0.92)",
              border: "1px solid rgba(255,255,255,0.2)",
              borderRadius: 12,
            }}
          />
          <Bar dataKey="v" fill="url(#barGrad)" radius={[0, 8, 8, 0]} />
          <defs>
            <linearGradient id="barGrad" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#a78bfa" />
              <stop offset="100%" stopColor="#fb923c" />
            </linearGradient>
          </defs>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
