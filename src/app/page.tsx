"use client";

import Link from "next/link";
import { motion } from "framer-motion";

export default function LandingPage() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center px-6 py-16 text-white">
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="max-w-4xl text-center"
      >
        <motion.div
          initial={{ scale: 0.9, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ delay: 0.2 }}
          className="mb-6 inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/10 px-4 py-2 backdrop-blur-sm"
        >
          <span className="text-2xl">🧠</span>
          <span className="text-sm font-medium">AI-Powered Mental Wellness</span>
        </motion.div>
        
        <h1 className="text-5xl font-bold leading-tight md:text-7xl">
          Your Digital Twin for{" "}
          <span className="bg-gradient-to-r from-amber-200 to-pink-200 bg-clip-text text-transparent">
            Mental Wellness
          </span>
        </h1>
        
        <p className="mt-6 text-xl text-white/90 md:text-2xl">
          Track patterns, prevent burnout, and grow with AI-powered insights.
          <br className="hidden md:block" />
          Your personal wellness companion that learns and evolves with you.
        </p>

        <div className="mt-12 grid gap-4 text-left sm:grid-cols-3">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 }}
            className="glass-card p-6"
          >
            <div className="text-3xl mb-3">📊</div>
            <h3 className="font-semibold text-lg mb-2">Real-time Analytics</h3>
            <p className="text-sm text-white/70">Track mood, sleep, focus, and stress with intelligent pattern recognition</p>
          </motion.div>
          
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4 }}
            className="glass-card p-6"
          >
            <div className="text-3xl mb-3">🎯</div>
            <h3 className="font-semibold text-lg mb-2">Burnout Prevention</h3>
            <p className="text-sm text-white/70">Early warning system detects stress patterns before they escalate</p>
          </motion.div>
          
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.5 }}
            className="glass-card p-6"
          >
            <div className="text-3xl mb-3">💬</div>
            <h3 className="font-semibold text-lg mb-2">AI Companion</h3>
            <p className="text-sm text-white/70">Supportive chat that adapts to your emotional state and needs</p>
          </motion.div>
        </div>
        
        <div className="mt-12 flex flex-wrap items-center justify-center gap-4">
          <Link
            href="/login"
            className="group relative overflow-hidden rounded-full bg-white px-10 py-4 text-lg font-semibold text-violet-900 shadow-2xl transition hover:scale-105"
          >
            <span className="relative z-10">Start Your Journey</span>
            <div className="absolute inset-0 bg-gradient-to-r from-amber-100 to-pink-100 opacity-0 transition group-hover:opacity-100" />
          </Link>
          <Link
            href="/dashboard"
            className="rounded-full border-2 border-white/40 px-10 py-4 text-lg font-semibold text-white backdrop-blur-sm transition hover:bg-white/20"
          >
            View Demo
          </Link>
        </div>

        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.8 }}
          className="mt-16 flex flex-wrap items-center justify-center gap-8 text-sm text-white/50"
        >
          <div className="flex items-center gap-2">
            <span className="text-green-400">✓</span> Privacy-first design
          </div>
          <div className="flex items-center gap-2">
            <span className="text-green-400">✓</span> No clinical diagnosis
          </div>
          <div className="flex items-center gap-2">
            <span className="text-green-400">✓</span> Science-backed metrics
          </div>
        </motion.div>
      </motion.div>
    </div>
  );
}
