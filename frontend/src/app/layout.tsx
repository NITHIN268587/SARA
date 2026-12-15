import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SARA — System for Autonomous Reasoning & Action",
  description: "Mission Control for multi-agent orchestration, HITL approvals, memory, MCP, and evals.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
