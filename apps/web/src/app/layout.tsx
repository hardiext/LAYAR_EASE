import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import "./globals.css";

export const metadata: Metadata = {
  title: "LAYAR — Rekomendasi Film dengan EASE",
  description:
    "Platform penemuan film berbasis model-based collaborative filtering EASE pada dataset MovieLens 100K.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className={GeistSans.variable}>
      <body className="min-h-screen bg-[#080808] text-white antialiased">
        {children}
      </body>
    </html>
  );
}
