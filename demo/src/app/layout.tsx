import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VibraFauna — Autonomous Farm & Wildlife Monitoring Simulator",
  description:
    "Multimodal ground vibration + computer vision for intelligent farm monitoring. A cinematic 3D digital twin.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-vf-bg text-white font-inter antialiased">
        {children}
      </body>
    </html>
  );
}
