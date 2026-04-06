import { NextResponse } from "next/server";
import type { CheckInInput, TwinHistoryPoint } from "@/lib/types";
import { buildWeeklyReport } from "@/lib/twin-engine";

export async function POST(req: Request) {
  try {
    const body = (await req.json()) as {
      history: TwinHistoryPoint[];
      checkinsByDate: Record<string, CheckInInput>;
    };
    if (!body.history) {
      return NextResponse.json({ error: "Missing history" }, { status: 400 });
    }
    const report = buildWeeklyReport(
      body.history,
      body.checkinsByDate ?? {}
    );
    return NextResponse.json({ report });
  } catch {
    return NextResponse.json({ error: "Invalid payload" }, { status: 400 });
  }
}
