"use client";

import { motion } from "framer-motion";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  createPost,
  listPosts,
  toggleSupport,
} from "@/lib/firestore-service";
import type { CommunityPost } from "@/lib/types";
import { DEMO_POSTS } from "@/lib/demo-data";
import Link from "next/link";

export default function CommunityPage() {
  const { user } = useAuth();
  const [posts, setPosts] = useState<CommunityPost[]>([]);
  const [content, setContent] = useState("");
  const [anonymous, setAnonymous] = useState(true);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    if (!user) {
      setPosts(DEMO_POSTS);
      setLoading(false);
      return;
    }
    const p = await listPosts();
    setPosts(p.length > 0 ? p : DEMO_POSTS);
    setLoading(false);
  }, [user]);

  useEffect(() => {
    queueMicrotask(() => {
      void load();
    });
  }, [load]);

  async function onCreate(e: FormEvent) {
    e.preventDefault();
    if (!user || !content.trim()) return;
    await createPost(user.uid, content.trim(), anonymous);
    setContent("");
    await load();
  }

  async function onSupport(postId: string) {
    if (!user) return;
    await toggleSupport(postId, user.uid);
    await load();
  }

  function formatTimeAgo(timestamp: number): string {
    const seconds = Math.floor((Date.now() - timestamp) / 1000);
    if (seconds < 60) return 'just now';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return `${days}d ago`;
  }

  return (
    <div className="space-y-8">
      <header>
        <motion.h1
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-3xl font-bold text-white md:text-4xl"
        >
          Community Support
        </motion.h1>
        <p className="mt-2 text-lg text-white/75">
          Share your journey, support others, and find connection in wellness
        </p>
      </header>

      {!user && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card border-blue-400/30 bg-blue-400/10 p-4"
        >
          <p className="text-blue-100 text-center">
            👥 Viewing community posts.{" "}
            <Link href="/login" className="font-semibold underline">
              Sign in
            </Link>{" "}
            to post and support others!
          </p>
        </motion.div>
      )}

      {user && (
        <motion.form
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          onSubmit={onCreate}
          className="glass-card space-y-4 p-6"
        >
          <h2 className="text-xl font-bold text-white">Share Your Story</h2>
          <label className="block text-sm text-white/80">
            What's on your mind?
            <textarea
              className="mt-2 w-full rounded-xl border border-white/15 bg-black/25 px-4 py-3 text-sm text-white outline-none ring-violet-300/40 focus:ring-2 placeholder:text-white/40"
              rows={4}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Share a win, a challenge, or a wellness tip that helped you today..."
            />
          </label>
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-2 text-sm text-white/75 cursor-pointer">
              <input
                type="checkbox"
                checked={anonymous}
                onChange={(e) => setAnonymous(e.target.checked)}
                className="rounded"
              />
              Post anonymously (recommended)
            </label>
            <button
              type="submit"
              disabled={!content.trim()}
              className="rounded-xl bg-gradient-to-r from-violet-500 to-pink-500 px-6 py-2.5 text-sm font-bold text-white shadow-lg transition hover:scale-105 disabled:opacity-50 disabled:hover:scale-100"
            >
              Post to Community
            </button>
          </div>
        </motion.form>
      )}

      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold text-white">Community Feed</h2>
        <div className="text-sm text-white/60">{posts.length} posts</div>
      </div>

      <section className="space-y-4">
        {loading && (
          <div className="flex items-center justify-center py-12">
            <div className="text-center">
              <div className="inline-block h-8 w-8 animate-spin rounded-full border-4 border-white/20 border-t-white"></div>
              <p className="mt-4 text-white/70">Loading community…</p>
            </div>
          </div>
        )}
        {!loading && posts.length === 0 && (
          <div className="glass-card p-12 text-center">
            <div className="text-5xl mb-4">🌱</div>
            <p className="text-white/60">Be the first to share in the community.</p>
          </div>
        )}
        {posts.map((post, i) => {
          const isSupported = user && post.supportedBy?.includes(user.uid);
          return (
            <motion.article
              key={post.id}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.03 }}
              className="glass-card p-6 hover:bg-white/5 transition-colors"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex items-center gap-3">
                  <div className="h-10 w-10 rounded-full bg-gradient-to-br from-violet-400 to-pink-400 flex items-center justify-center text-white font-bold">
                    {post.anonymous ? "👤" : "👨"}
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-white">
                      {post.anonymous ? "Anonymous Explorer" : "Community Member"}
                    </p>
                    <p className="text-xs text-white/50">
                      {formatTimeAgo(post.createdAt)}
                    </p>
                  </div>
                </div>
              </div>
              <p className="mt-4 text-white/90 leading-relaxed">{post.content}</p>
              <div className="mt-5 flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => user && void onSupport(post.id)}
                  disabled={!user}
                  className={`rounded-full border px-5 py-2 text-sm font-semibold transition ${
                    isSupported
                      ? "border-amber-400/50 bg-amber-400/20 text-amber-200"
                      : "border-white/20 text-white/80 hover:bg-white/10"
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {isSupported ? "💛" : "🤍"} {post.supportCount ?? post.supportedBy?.length ?? 0} Support
                </button>
                {post.supportCount > 10 && (
                  <span className="text-xs text-amber-300 font-semibold">
                    🌟 Trending
                  </span>
                )}
              </div>
            </motion.article>
          );
        })}
      </section>

      <div className="glass-card p-6 text-center">
        <h3 className="text-lg font-bold text-white mb-2">Community Guidelines</h3>
        <p className="text-sm text-white/70 max-w-2xl mx-auto">
          Be kind, supportive, and respectful. Share your experiences to help others.
          This is a judgment-free space for mental wellness support.
        </p>
      </div>
    </div>
  );
}
