import { NextResponse } from "next/server";
import type { CheckInInput, DigitalTwinState } from "@/lib/types";
import { updateDigitalTwin } from "@/lib/twin-engine";

/**
 * Stateless twin computation — mirrors client logic for demos/tests.
 */
export async function POST(req: Request) {
  try {
    const body = (await req.json()) as {
      input: CheckInInput;
      prev?: DigitalTwinState | null;
      streak: number;
      totalCheckIns: number;
    };
    if (!body.input) {
      return NextResponse.json({ error: "Missing input" }, { status: 400 });
    }
    const twin = updateDigitalTwin(
      body.prev ?? null,
      body.input,
      body.streak ?? 1,
      body.totalCheckIns ?? 1
    );
    return NextResponse.json({ twin });
  } catch {
    return NextResponse.json({ error: "Invalid payload" }, { status: 400 });
  }
}
