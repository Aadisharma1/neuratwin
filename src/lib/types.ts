/** NeuraTwin — shared types & Firestore shapes */

export type BurnoutRisk = "LOW" | "MEDIUM" | "HIGH";

export type BehavioralArchetype =
  | "Focused Achiever"
  | "Burnout Risk"
  | "Balanced Explorer"
  | "Inconsistent Sprinter";

export interface CheckInInput {
  mood: number;
  sleep: number;
  hydration: number;
  focus: number;
  /** Higher = more screen time (more draining). */
  screenTime: number;
  physicalActivity: number;
  relaxation: number;
}

export interface CheckInRecord extends CheckInInput {
  id?: string;
  userId: string;
  date: string;
  wellnessScore: number;
  traits: string[];
  burnoutRisk: BurnoutRisk;
  createdAt: number;
}

export interface TwinHistoryPoint {
  date: string;
  wellnessScore: number;
  energy: number;
  stress: number;
  focus: number;
}

export interface DigitalTwinState {
  energy: number;
  stress: number;
  focus: number;
  consistency: number;
  wellnessScore: number;
  burnoutRisk: BurnoutRisk;
  archetype: BehavioralArchetype | string;
  level: number;
  history: TwinHistoryPoint[];
  updatedAt: number;
}

export interface UserProfile {
  uid: string;
  email: string | null;
  displayName: string;
  streak: number;
  lastCheckInDate: string | null;
  twinLevel: number;
  totalCheckIns: number;
  createdAt: number;
}

export interface CommunityPost {
  id: string;
  userId: string;
  /** Display as anonymous in UI */
  anonymous: boolean;
  content: string;
  supportCount: number;
  supportedBy: string[];
  createdAt: number;
}

export interface ReminderDoc {
  id: string;
  userId: string;
  label: string;
  type: "water" | "walk" | "rest" | "custom";
  scheduledFor: string;
  done: boolean;
  createdAt: number;
}

export type AchievementType =
  | "streak_7"
  | "hydration_hero"
  | "focus_master"
  | "first_checkin"
  | "level_5";

export interface AchievementDoc {
  id: string;
  userId: string;
  type: AchievementType;
  unlockedAt: number;
}

export interface TrendAnalysis {
  direction: "improvement" | "decline" | "consistent";
  deltaWellness: number;
  recentAvg: number;
  previousAvg: number;
  message: string;
}

export interface WeeklyReport {
  weekLabel: string;
  moodChangePct: number;
  bestDay: string;
  summaryLines: string[];
  wellnessAvg: number;
}
