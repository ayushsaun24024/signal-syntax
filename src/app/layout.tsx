import type { Metadata } from "next";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";
import { Toaster } from "@/components/ui/toaster";
import PwaInstaller from "@/components/pwa-installer";
import LivingBackground from "@/components/living-background";

export const metadata: Metadata = {
  title: "Signal & Syntax | Ayush Saun",
  description: "Portfolio of Ayush Saun, a Research Engineer specializing in Speech AI, NLP, and Applied Machine Learning.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <head>
        <link rel="manifest" href="/manifest.json" />
        <meta name="theme-color" content="#0b1120" />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
      </head>
      <body className="font-body antialiased">
        <ThemeProvider>
          <LivingBackground />
          <div className="fixed inset-0 -z-10 bg-grid" />
          <div className="relative z-10">
            {children}
          </div>
          <Toaster />
          <PwaInstaller />
        </ThemeProvider>
      </body>
    </html>
  );
}
