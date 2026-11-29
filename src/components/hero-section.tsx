"use client";

import { Button } from "@/components/ui/button";
import { Download, Mouse } from "lucide-react";

const HeroSection = () => {
  const handleScroll = (e: React.MouseEvent<HTMLAnchorElement, MouseEvent>) => {
    e.preventDefault();
    const href = e.currentTarget.href;
    const targetId = href.replace(/.*#/, "");
    const elem = document.getElementById(targetId);
    elem?.scrollIntoView({
      behavior: "smooth",
    });
  };

  return (
    <section id="home" className="relative min-h-[calc(100vh-4rem)] w-full flex items-center">
      <div className="container mx-auto flex max-w-5xl flex-col items-center justify-center text-center py-20">
        <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-border bg-card/50 px-4 py-1.5 text-sm font-code text-muted-foreground">
          <span className="relative flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-accent opacity-75"></span>
            <span className="relative inline-flex h-2 w-2 rounded-full bg-accent"></span>
          </span>
          Research Engineer @ StaQu Technologies
        </div>
        <h1 className="font-headline text-5xl font-extrabold tracking-tight text-foreground sm:text-7xl lg:text-8xl">
          Ayush Saun
        </h1>
        <p className="mt-6 max-w-2xl text-lg tracking-tight text-muted-foreground sm:text-xl">
          Building <span className="text-gradient font-semibold">Speech AI</span>,{" "}
          <span className="text-gradient font-semibold">NLP</span>, and applied ML systems —
          from deepfake detection to agentic RAG pipelines.
        </p>
        <div className="mt-8 flex flex-col sm:flex-row gap-4">
          <Button size="lg" asChild>
            <a href="./data/Resume.pdf" download>
              <Download className="mr-2 h-5 w-5" />
              Download CV
            </a>
          </Button>
          <Button size="lg" variant="outline" asChild>
            <a href="#contact" onClick={handleScroll}>
              Contact Me
            </a>
          </Button>
        </div>
      </div>
      <div className="absolute bottom-10 left-1/2 -translate-x-1/2">
        <a href="#about" aria-label="Scroll down" onClick={handleScroll}>
          <div className="flex items-center text-muted-foreground opacity-75 transition-opacity hover:opacity-100">
            <Mouse className="h-8 w-8 animate-bounce" />
          </div>
        </a>
      </div>
    </section>
  );
};

export default HeroSection;
