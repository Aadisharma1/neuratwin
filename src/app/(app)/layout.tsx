import { AppShell } from "@/components/AppShell";
import { Protected } from "@/components/Protected";

export default function AppAreaLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <Protected>
      <AppShell>{children}</AppShell>
    </Protected>
  );
}
