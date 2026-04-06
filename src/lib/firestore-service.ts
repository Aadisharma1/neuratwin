/**
 * Firestore access layer — uses modular SDK.
 * Collection layout (top-level):
 * - users/{uid}
 * - checkins/{docId} — fields: userId, date, ...
 * - twins/{uid}
 * - posts/{postId}
 * - reminders/{reminderId}
 * - achievements/{achievementId}
 */

import {
  addDoc,
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  setDoc,
  updateDoc,
  where,
  writeBatch,
  type DocumentData,
} from "firebase/firestore";
import { getDb } from "./firebase";
import type {
  AchievementDoc,
  AchievementType,
  CheckInInput,
  CheckInRecord,
  CommunityPost,
  DigitalTwinState,
  ReminderDoc,
  UserProfile,
} from "./types";
import {
  calculateWellnessScore,
  detectBurnout,
  extractTraits,
  updateDigitalTwin,
} from "./twin-engine";

const USERS = "users";
const CHECKINS = "checkins";
const TWINS = "twins";
const POSTS = "posts";
const REMINDERS = "reminders";
const ACHIEVEMENTS = "achievements";

function todayStr(): string {
  return new Date().toISOString().slice(0, 10);
}

function yesterdayStr(): string {
  const d = new Date();
  d.setDate(d.getDate() - 1);
  return d.toISOString().slice(0, 10);
}

export async function getUserProfile(uid: string): Promise<UserProfile | null> {
  const snap = await getDoc(doc(getDb(), USERS, uid));
  if (!snap.exists()) return null;
  return snap.data() as UserProfile;
}

export async function ensureUserProfile(
  uid: string,
  email: string | null,
  displayName: string
): Promise<UserProfile> {
  const ref = doc(getDb(), USERS, uid);
  const snap = await getDoc(ref);
  if (snap.exists()) return snap.data() as UserProfile;
  const profile: UserProfile = {
    uid,
    email,
    displayName,
    streak: 0,
    lastCheckInDate: null,
    twinLevel: 1,
    totalCheckIns: 0,
    createdAt: Date.now(),
  };
  await setDoc(ref, profile);
  return profile;
}

/** Returns new streak value after check-in */
export function computeStreakAfterCheckIn(
  lastCheckInDate: string | null,
  currentStreak: number
): number {
  const t = todayStr();
  if (lastCheckInDate === t) return currentStreak;
  const y = yesterdayStr();
  if (lastCheckInDate === y) return currentStreak + 1;
  return 1;
}

export async function getTwin(uid: string): Promise<DigitalTwinState | null> {
  const snap = await getDoc(doc(getDb(), TWINS, uid));
  if (!snap.exists()) return null;
  return snap.data() as DigitalTwinState;
}

export async function saveTwin(uid: string, twin: DigitalTwinState): Promise<void> {
  await setDoc(doc(getDb(), TWINS, uid), { ...twin, userId: uid }, { merge: true });
}

export async function listCheckIns(
  uid: string,
  max = 60
): Promise<CheckInRecord[]> {
  const q = query(
    collection(getDb(), CHECKINS),
    where("userId", "==", uid),
    limit(max * 2)
  );
  const snaps = await getDocs(q);
  const rows = snaps.docs.map((d) => {
    const data = d.data() as DocumentData;
    return { ...data, id: d.id } as CheckInRecord;
  });
  rows.sort((a, b) => b.date.localeCompare(a.date));
  return rows.slice(0, max);
}

export async function getCheckInMap(
  uid: string
): Promise<Record<string, CheckInInput>> {
  const rows = await listCheckIns(uid, 90);
  const map: Record<string, CheckInInput> = {};
  for (const r of rows) {
    map[r.date] = {
      mood: r.mood,
      sleep: r.sleep,
      hydration: r.hydration,
      focus: r.focus,
      screenTime: r.screenTime,
      physicalActivity: r.physicalActivity,
      relaxation: r.relaxation,
    };
  }
  return map;
}

export async function submitCheckIn(
  uid: string,
  input: CheckInInput
): Promise<{ twin: DigitalTwinState; profile: UserProfile; checkIn: CheckInRecord }> {
  const db = getDb();
  const profileRef = doc(db, USERS, uid);
  const profileSnap = await getDoc(profileRef);
  const profile = profileSnap.exists()
    ? (profileSnap.data() as UserProfile)
    : await ensureUserProfile(uid, null, "Explorer");

  const date = todayStr();
  const wellnessScore = calculateWellnessScore(input);
  const traits = extractTraits(input);
  const burnoutRisk = detectBurnout(input, traits);

  const streak = computeStreakAfterCheckIn(profile.lastCheckInDate, profile.streak);
  const totalCheckIns =
    profile.lastCheckInDate === date ? profile.totalCheckIns : profile.totalCheckIns + 1;

  const prevTwin = await getTwin(uid);
  const twin = updateDigitalTwin(prevTwin, input, streak, totalCheckIns);

  const checkIn: CheckInRecord = {
    userId: uid,
    date,
    ...input,
    wellnessScore,
    traits,
    burnoutRisk,
    createdAt: Date.now(),
  };

  const batch = writeBatch(db);
  const checkInId = `${uid}_${date}`;
  batch.set(doc(db, CHECKINS, checkInId), checkIn);
  batch.set(
    profileRef,
    {
      streak,
      lastCheckInDate: date,
      totalCheckIns,
      twinLevel: twin.level,
    },
    { merge: true }
  );
  batch.set(doc(db, TWINS, uid), { ...twin, userId: uid }, { merge: true });
  await batch.commit();

  await unlockAchievements(uid, {
    streak,
    traits,
    twinLevel: twin.level,
    totalCheckIns,
    hydration: input.hydration,
    focus: input.focus,
  });

  const updatedProfile = (await getDoc(profileRef)).data() as UserProfile;
  return { twin, profile: updatedProfile, checkIn };
}

async function unlockAchievements(
  uid: string,
  ctx: {
    streak: number;
    traits: string[];
    twinLevel: number;
    totalCheckIns: number;
    hydration: number;
    focus: number;
  }
): Promise<void> {
  const unlocked = await listAchievementTypes(uid);
  const toAdd: AchievementType[] = [];
  if (ctx.totalCheckIns >= 1 && !unlocked.has("first_checkin")) {
    toAdd.push("first_checkin");
  }
  if (ctx.streak >= 7 && !unlocked.has("streak_7")) {
    toAdd.push("streak_7");
  }
  if (ctx.hydration >= 80 && ctx.traits.includes("hydrated") && !unlocked.has("hydration_hero")) {
    toAdd.push("hydration_hero");
  }
  if (ctx.focus >= 85 && !unlocked.has("focus_master")) {
    toAdd.push("focus_master");
  }
  if (ctx.twinLevel >= 5 && !unlocked.has("level_5")) {
    toAdd.push("level_5");
  }

  const db = getDb();
  for (const type of toAdd) {
    const id = `${uid}_${type}`;
    const docRef = doc(db, ACHIEVEMENTS, id);
    const snap = await getDoc(docRef);
    if (!snap.exists()) {
      await setDoc(docRef, {
        id,
        userId: uid,
        type,
        unlockedAt: Date.now(),
      } satisfies AchievementDoc);
    }
  }
}

async function listAchievementTypes(uid: string): Promise<Set<AchievementType>> {
  const q = query(collection(getDb(), ACHIEVEMENTS), where("userId", "==", uid));
  const snaps = await getDocs(q);
  return new Set(snaps.docs.map((d) => (d.data() as AchievementDoc).type));
}

export async function listAchievements(uid: string): Promise<AchievementDoc[]> {
  const q = query(collection(getDb(), ACHIEVEMENTS), where("userId", "==", uid));
  const snaps = await getDocs(q);
  return snaps.docs.map((d) => {
    const data = d.data() as AchievementDoc;
    return { ...data, id: d.id };
  });
}

export async function listPosts(): Promise<CommunityPost[]> {
  const q = query(collection(getDb(), POSTS), limit(80));
  const snaps = await getDocs(q);
  const rows = snaps.docs.map((d) => {
    const data = d.data() as CommunityPost;
    return { ...data, id: d.id };
  });
  rows.sort((a, b) => b.createdAt - a.createdAt);
  return rows.slice(0, 40);
}

export async function createPost(
  uid: string,
  content: string,
  anonymous: boolean
): Promise<void> {
  await addDoc(collection(getDb(), POSTS), {
    userId: uid,
    anonymous,
    content,
    supportCount: 0,
    supportedBy: [],
    createdAt: Date.now(),
  });
}

export async function toggleSupport(postId: string, uid: string): Promise<void> {
  const ref = doc(getDb(), POSTS, postId);
  const snap = await getDoc(ref);
  if (!snap.exists()) return;
  const post = snap.data() as CommunityPost;
  const supportedBy = post.supportedBy ?? [];
  const has = supportedBy.includes(uid);
  const next = has
    ? supportedBy.filter((x) => x !== uid)
    : [...supportedBy, uid];
  await updateDoc(ref, {
    supportedBy: next,
    supportCount: next.length,
  });
}

export async function listReminders(uid: string): Promise<ReminderDoc[]> {
  const q = query(
    collection(getDb(), REMINDERS),
    where("userId", "==", uid),
    limit(80)
  );
  const snaps = await getDocs(q);
  const rows = snaps.docs.map((d) => {
    const data = d.data() as ReminderDoc;
    return { ...data, id: d.id };
  });
  rows.sort((a, b) => a.scheduledFor.localeCompare(b.scheduledFor));
  return rows.slice(0, 50);
}

export async function addReminder(
  uid: string,
  payload: Omit<ReminderDoc, "id" | "userId" | "createdAt">
): Promise<void> {
  await addDoc(collection(getDb(), REMINDERS), {
    userId: uid,
    ...payload,
    createdAt: Date.now(),
  });
}

export async function deleteReminder(id: string): Promise<void> {
  await deleteDoc(doc(getDb(), REMINDERS, id));
}

/** Demo / professor mode — seeds synthetic twin history (optional). */
export async function seedSampleTwin(uid: string): Promise<void> {
  const history = Array.from({ length: 14 }).map((_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (13 - i));
    const date = d.toISOString().slice(0, 10);
    const wellnessScore = 55 + Math.round(20 * Math.sin(i / 2) + i);
    return {
      date,
      wellnessScore: Math.min(100, Math.max(30, wellnessScore)),
      energy: 0.5 + i * 0.02,
      stress: 0.55 - i * 0.015,
      focus: 0.52 + i * 0.01,
    };
  });
  const twin: DigitalTwinState = {
    energy: 0.62,
    stress: 0.42,
    focus: 0.68,
    consistency: 0.55,
    wellnessScore: history[history.length - 1]!.wellnessScore,
    burnoutRisk: "LOW",
    archetype: "Balanced Explorer",
    level: 3,
    history,
    updatedAt: Date.now(),
  };
  await saveTwin(uid, twin);
}
