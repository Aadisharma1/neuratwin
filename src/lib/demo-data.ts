import type { DigitalTwinState, UserProfile, CheckInInput, ReminderDoc, AchievementDoc, CommunityPost } from "./types";

export const DEMO_USER: UserProfile = {
  uid: "demo-user",
  email: "demo@neuratwin.app",
  displayName: "Alex Chen",
  streak: 28,
  lastCheckInDate: new Date().toISOString().slice(0, 10),
  twinLevel: 5,
  totalCheckIns: 127,
  createdAt: Date.now() - 127 * 24 * 60 * 60 * 1000,
};

export const DEMO_TWIN: DigitalTwinState = {
  energy: 0.78,
  stress: 0.32,
  focus: 0.85,
  consistency: 0.82,
  wellnessScore: 82,
  burnoutRisk: "LOW",
  archetype: "Focused Achiever",
  level: 5,
  history: Array.from({ length: 90 }, (_, i) => {
    const date = new Date();
    date.setDate(date.getDate() - (89 - i));
    const dayOfWeek = date.getDay();
    const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;
    
    // Create realistic patterns
    const weekPattern = Math.sin(i / 7) * 8;
    const monthPattern = Math.cos(i / 30) * 12;
    const trendUp = i * 0.15;
    const randomNoise = (Math.random() - 0.5) * 10;
    const weekendBoost = isWeekend ? 5 : 0;
    
    const baseScore = 58 + weekPattern + monthPattern + trendUp + randomNoise + weekendBoost;
    const wellnessScore = Math.round(Math.min(95, Math.max(35, baseScore)));
    
    return {
      date: date.toISOString().slice(0, 10),
      wellnessScore,
      energy: Math.min(0.95, Math.max(0.3, 0.45 + Math.sin(i / 5) * 0.2 + i * 0.004 + (isWeekend ? 0.1 : 0))),
      stress: Math.min(0.85, Math.max(0.15, 0.55 - Math.sin(i / 4) * 0.18 - i * 0.003 - (isWeekend ? 0.15 : 0))),
      focus: Math.min(0.92, Math.max(0.4, 0.55 + Math.cos(i / 6) * 0.18 + i * 0.003)),
    };
  }),
  updatedAt: Date.now(),
};

export const DEMO_CHECKIN_MAP: Record<string, CheckInInput> = (() => {
  const map: Record<string, CheckInInput> = {};
  for (let i = 0; i < 90; i++) {
    const date = new Date();
    date.setDate(date.getDate() - (89 - i));
    const dateStr = date.toISOString().slice(0, 10);
    const dayOfWeek = date.getDay();
    const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;
    const isMonday = dayOfWeek === 1;
    
    // Realistic patterns
    const weekendBoost = isWeekend ? 15 : 0;
    const mondayDip = isMonday ? -10 : 0;
    const improvementTrend = i * 0.12;
    
    map[dateStr] = {
      mood: Math.round(Math.min(95, Math.max(40, 55 + Math.random() * 25 + weekendBoost + mondayDip + improvementTrend))),
      sleep: Math.round(Math.min(95, Math.max(45, 60 + Math.random() * 20 + weekendBoost + improvementTrend))),
      hydration: Math.round(Math.min(95, Math.max(50, 65 + Math.random() * 20 + improvementTrend))),
      focus: Math.round(Math.min(95, Math.max(50, 65 + Math.random() * 22 + improvementTrend))),
      screenTime: Math.round(Math.min(85, Math.max(25, 45 + Math.random() * 25 - weekendBoost - improvementTrend * 0.5))),
      physicalActivity: Math.round(Math.min(90, Math.max(30, 50 + Math.random() * 30 + weekendBoost + improvementTrend))),
      relaxation: Math.round(Math.min(90, Math.max(40, 55 + Math.random() * 25 + weekendBoost + improvementTrend))),
    };
  }
  return map;
})();

export const DEMO_REMINDERS: ReminderDoc[] = [
  {
    id: "r1",
    userId: "demo-user",
    label: "Morning hydration 💧",
    type: "water",
    scheduledFor: "8:00 AM",
    done: false,
    createdAt: Date.now() - 15 * 24 * 60 * 60 * 1000,
  },
  {
    id: "r2",
    userId: "demo-user",
    label: "Midday water break",
    type: "water",
    scheduledFor: "12:30 PM",
    done: false,
    createdAt: Date.now() - 15 * 24 * 60 * 60 * 1000,
  },
  {
    id: "r3",
    userId: "demo-user",
    label: "Afternoon walk 🚶",
    type: "walk",
    scheduledFor: "3:00 PM",
    done: false,
    createdAt: Date.now() - 12 * 24 * 60 * 60 * 1000,
  },
  {
    id: "r4",
    userId: "demo-user",
    label: "Evening stretch",
    type: "rest",
    scheduledFor: "6:30 PM",
    done: false,
    createdAt: Date.now() - 8 * 24 * 60 * 60 * 1000,
  },
  {
    id: "r5",
    userId: "demo-user",
    label: "Meditation session 🧘",
    type: "rest",
    scheduledFor: "9:00 PM",
    done: false,
    createdAt: Date.now() - 5 * 24 * 60 * 60 * 1000,
  },
];

export const DEMO_ACHIEVEMENTS: AchievementDoc[] = [
  {
    id: "a1",
    userId: "demo-user",
    type: "first_checkin",
    unlockedAt: Date.now() - 127 * 24 * 60 * 60 * 1000,
  },
  {
    id: "a2",
    userId: "demo-user",
    type: "streak_7",
    unlockedAt: Date.now() - 120 * 24 * 60 * 60 * 1000,
  },
  {
    id: "a3",
    userId: "demo-user",
    type: "hydration_hero",
    unlockedAt: Date.now() - 85 * 24 * 60 * 60 * 1000,
  },
  {
    id: "a4",
    userId: "demo-user",
    type: "focus_master",
    unlockedAt: Date.now() - 45 * 24 * 60 * 60 * 1000,
  },
  {
    id: "a5",
    userId: "demo-user",
    type: "level_5",
    unlockedAt: Date.now() - 10 * 24 * 60 * 60 * 1000,
  },
];

export const DEMO_POSTS: CommunityPost[] = [
  {
    id: "p1",
    userId: "user1",
    anonymous: true,
    content: "Finally hit a 30-day streak! The consistency has really helped me notice patterns in my energy levels. Small wins matter. 🎉",
    supportCount: 24,
    supportedBy: ["user2", "user3", "user4"],
    createdAt: Date.now() - 2 * 60 * 60 * 1000,
  },
  {
    id: "p2",
    userId: "user2",
    anonymous: false,
    content: "Anyone else notice how much screen time affects their sleep quality? I've been tracking it for 2 weeks and the correlation is wild.",
    supportCount: 18,
    supportedBy: ["user1", "user5"],
    createdAt: Date.now() - 5 * 60 * 60 * 1000,
  },
  {
    id: "p3",
    userId: "user3",
    anonymous: true,
    content: "The burnout risk indicator caught me before I crashed. Took a mental health day and feel so much better. This app is a lifesaver.",
    supportCount: 31,
    supportedBy: ["user1", "user2", "user4", "user5"],
    createdAt: Date.now() - 8 * 60 * 60 * 1000,
  },
  {
    id: "p4",
    userId: "user4",
    anonymous: false,
    content: "Pro tip: Set reminders for water breaks. My hydration score went from 45 to 85 in just two weeks. Game changer! 💧",
    supportCount: 15,
    supportedBy: ["user2", "user3"],
    createdAt: Date.now() - 12 * 60 * 60 * 1000,
  },
  {
    id: "p5",
    userId: "user5",
    anonymous: true,
    content: "Loving the Aura AI companion. It's like having a supportive friend who actually understands what you're going through.",
    supportCount: 22,
    supportedBy: ["user1", "user3", "user4"],
    createdAt: Date.now() - 18 * 60 * 60 * 1000,
  },
  {
    id: "p6",
    userId: "user6",
    anonymous: false,
    content: "Week 12 update: My 'Focused Achiever' archetype evolved from 'Inconsistent Sprinter'. The progress tracking really motivates me.",
    supportCount: 27,
    supportedBy: ["user1", "user2", "user5"],
    createdAt: Date.now() - 24 * 60 * 60 * 1000,
  },
];

export function useDemoData() {
  return {
    user: DEMO_USER,
    twin: DEMO_TWIN,
    checkinMap: DEMO_CHECKIN_MAP,
    reminders: DEMO_REMINDERS,
    achievements: DEMO_ACHIEVEMENTS,
    posts: DEMO_POSTS,
  };
}
