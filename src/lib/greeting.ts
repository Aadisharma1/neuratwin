export function timeGreeting(name: string): string {
  const h = new Date().getHours();
  const n = name.trim() || "friend";
  if (h < 5) return `Still up? Take it easy, ${n} 🌙`;
  if (h < 12) return `Good morning, ${n} ☀️`;
  if (h < 17) return `Good afternoon, ${n} 🌤️`;
  if (h < 22) return `Good evening, ${n} 🌆`;
  return `Hello, night owl ${n} 🦉`;
}
