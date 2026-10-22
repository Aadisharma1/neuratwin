# 🧠 NeuraTwin - AI-Powered Mental Wellness Digital Twin

> Your personal wellness companion that learns, evolves, and helps prevent burnout through intelligent pattern recognition.

![Next.js](https://img.shields.io/badge/Next.js-16.2-black?style=flat-square&logo=next.js)
![TypeScript](https://img.shields.io/badge/TypeScript-5.0-blue?style=flat-square&logo=typescript)
![Firebase](https://img.shields.io/badge/Firebase-12.11-orange?style=flat-square&logo=firebase)

## ✨ Features

### 🎯 Core Functionality
- **Daily Check-ins** - Track 7 wellness metrics: mood, sleep, hydration, focus, screen time, activity, relaxation
- **AI-Powered Insights** - Behavioral archetype classification and pattern recognition
- **Burnout Prediction** - Early warning system with LOW/MEDIUM/HIGH risk indicators
- **Digital Twin Evolution** - 5-level progression system that grows with your consistency
- **Streak Tracking** - Gamified daily check-in streaks with fire emoji motivation

### 📊 Intelligence & Analytics
- **90-Day History** - Comprehensive wellness tracking with trend analysis
- **Weekly Reports** - Automated intelligence summaries with mood change tracking
- **Trait Detection** - Real-time behavioral tags (hydrated, focused, overstimulated, etc.)
- **Archetype System** - 4 behavioral profiles: Focused Achiever, Balanced Explorer, Inconsistent Sprinter, Burnout Risk

### 🎮 Gamification
- **Achievement Badges** - 5 unlockable achievements with progress tracking
- **Level System** - Twin evolution from Level 1 to Level 5
- **Consistency Score** - Visual progress bars and metrics
- **Journey Stats** - Days since start, total check-ins, wellness averages

### 🤝 Community Support
- **Anonymous Sharing** - Post wins, challenges, and wellness tips
- **Support System** - Like/support posts from other users
- **Trending Posts** - See what's resonating with the community
- **Safe Space** - Judgment-free mental wellness support

### 🔔 Smart Reminders
- **Custom Schedules** - Water breaks, walks, meditation, rest
- **Dashboard Integration** - Quick view of upcoming reminders
- **Habit Stacking** - Link wellness activities to existing routines

## 🚀 Quick Start

### Prerequisites
- Node.js 20+ (LTS recommended)
- Firebase account (free tier works)

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd neuratwin

# Install dependencies
npm install

# Start development server
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) and click **"View Demo"** to see the app with 90 days of sample data!

### Firebase Setup (Optional)

1. Create a Firebase project at [console.firebase.google.com](https://console.firebase.google.com)
2. Enable **Email/Password** authentication
3. Create a **Firestore database** (start in test mode)
4. Copy your Firebase config to `.env.local`:

```env
NEXT_PUBLIC_FIREBASE_API_KEY=your-api-key
NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN=your-project.firebaseapp.com
NEXT_PUBLIC_FIREBASE_PROJECT_ID=your-project-id
NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET=your-project.appspot.com
NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID=your-sender-id
NEXT_PUBLIC_FIREBASE_APP_ID=your-app-id
```

5. Restart the dev server

## 🎨 Tech Stack

- **Framework:** Next.js 16 with App Router
- **Language:** TypeScript
- **Database:** Firebase Firestore
- **Authentication:** Firebase Auth
- **Styling:** Tailwind CSS 4
- **Animations:** Framer Motion
- **Charts:** Recharts
- **Deployment:** Vercel-ready

## 📱 Pages & Routes

- `/` - Landing page with feature showcase
- `/dashboard` - Main wellness dashboard with charts
- `/check-in` - Daily wellness metric input
- `/insights` - AI-powered analysis and recommendations
- `/progress` - Streaks, achievements, and levels
- `/community` - Anonymous support and sharing
- `/aura` - AI chat companion (coming soon)
- `/reminders` - Wellness reminder management

## 🧪 Demo Mode

The app includes a comprehensive demo mode with:
- **90 days** of realistic wellness data
- **127 check-ins** with patterns (weekend boosts, Monday dips)
- **28-day active streak**
- **Level 5 twin** (max level)
- **5 unlocked achievements**
- **6 community posts** with engagement

No login required - perfect for demos and presentations!

## 🏗️ Project Structure

```
neuratwin/
├── src/
│   ├── app/              # Next.js app router pages
│   │   ├── (app)/        # Protected app routes
│   │   ├── api/          # API endpoints
│   │   └── login/        # Authentication
│   ├── components/       # React components
│   │   ├── charts/       # Data visualizations
│   │   └── ...
│   ├── context/          # React context (Auth)
│   ├── lib/              # Core logic
│   │   ├── demo-data.ts  # Demo mode data
│   │   ├── firebase.ts   # Firebase config
│   │   ├── twin-engine.ts # AI algorithms
│   │   └── types.ts      # TypeScript types
│   └── data/             # Static data
├── public/               # Static assets
└── ...config files
```

## 🎯 Key Algorithms

### Wellness Score Calculation
Weighted average of 7 metrics with screen time penalty:
- Mood: 20%
- Sleep: 20%
- Focus: 15%
- Screen Time: 15% (inverted)
- Hydration: 10%
- Physical Activity: 10%
- Relaxation: 10%

### Burnout Detection
Multi-factor analysis:
- Sleep quality < 35 + Mood < 35 + Screen Time > 75 = HIGH
- 3+ medium signals (sleep < 45, mood < 45, etc.) = HIGH
- 1+ medium signal = MEDIUM
- Otherwise = LOW

### Archetype Classification
Based on stress, focus, consistency, and burnout risk:
- **Focused Achiever:** High focus (>72%) + High consistency (>55%)
- **Burnout Risk:** High stress (>72%) or HIGH burnout
- **Inconsistent Sprinter:** Low consistency (<35%) + High variance
- **Balanced Explorer:** Default healthy state

## 🚢 Deployment

### Vercel (Recommended)

```bash
# Build for production
npm run build

# Deploy to Vercel
vercel deploy
```

Add environment variables in Vercel dashboard.

### Other Platforms

The app is a standard Next.js application and can be deployed to:
- Netlify
- AWS Amplify
- Firebase Hosting
- Any Node.js hosting

## 🤝 Contributing

This is a hackathon project, but contributions are welcome!

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - feel free to use this project for learning or building upon.

## 🙏 Acknowledgments

- Built with Next.js, Firebase, and modern web technologies
- Inspired by the need for supportive, non-clinical mental wellness tools
- Designed to feel friendly and encouraging, not medical or judgmental

## 📞 Support

For questions or issues, please open an issue on GitHub.

---

**Built with ❤️ for mental wellness awareness**

---

## Research project (`research/`)

This repository also contains a **scientific research rebuild** of the
Neura Twin system under [`research/`](research/). It is a separate codebase
from the Next.js app above and is deployed independently.

```bash
git clone https://github.com/Aadisharma1/neuratwin.git
cd neuratwin/research
bash scripts/setup_cluster.sh --stage all
```

- **What it is:** a participant-disjoint forecasting pipeline (a
  Time-Series Transformer plus seven pre-registered baselines), a
  risk-conditioned QLoRA generator, a deterministic safety layer, and a
  provenance gate that refuses an unlicensed run.
- **What it claims:** prediction of a future PHQ-4 *screening score*. It
  does not claim cognitive-fatigue measurement, burnout diagnosis, or
  prevention.
- **Full step-by-step GPU instructions:** [`research/docs/GPU_STEPS.md`](research/docs/GPU_STEPS.md)
- **Audit and evidence:** [`research/docs/CLAIMS_LEDGER.md`](research/docs/CLAIMS_LEDGER.md),
  [`research/docs/REVIEW_LOG.md`](research/docs/REVIEW_LOG.md)

The app in this repository and the research codebase in `research/` are
maintained independently; the research project does not import from the app.
