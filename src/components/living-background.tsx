"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { TreePine, Snowflake, Waves, Mountain } from "lucide-react";

type TimeTheme = {
  name: string;
  sky: [string, string];
  sunMoon: { color: string; glow: string };
  starsVisible: number; // 0-1 opacity multiplier
  lightness: number; // overall brightness multiplier for biome colors
};

const TIME_THEMES: TimeTheme[] = [
  { name: "Morning", sky: ["#bfe3f5", "#fdf1d6"], sunMoon: { color: "#ffd77a", glow: "rgba(255,215,122,0.45)" }, starsVisible: 0, lightness: 1.0 },
  { name: "Afternoon", sky: ["#4fb3e8", "#aee1f7"], sunMoon: { color: "#fff2a8", glow: "rgba(255,242,168,0.5)" }, starsVisible: 0, lightness: 1.08 },
  { name: "Evening", sky: ["#2b1f4a", "#f3845a"], sunMoon: { color: "#ffb27a", glow: "rgba(255,160,100,0.5)" }, starsVisible: 0.6, lightness: 0.8 },
  { name: "Night", sky: ["#060a1a", "#101a35"], sunMoon: { color: "#dfe8ff", glow: "rgba(190,210,255,0.35)" }, starsVisible: 1, lightness: 0.55 },
];

type Biome = {
  name: string;
  hillsFar: string;
  hillsNear: string;
  ground: string;
  groundTop: string;
  obstacleColor: string;
  obstacleKind: "bush" | "pine" | "crystal" | "wave";
  cloudColor: string;
  birds: boolean;
  icon: typeof TreePine;
};

const BIOMES: Biome[] = [
  {
    name: "Plains",
    hillsFar: "#9fcfb0", hillsNear: "#6fb389", ground: "#4f8f66", groundTop: "#5fa876",
    obstacleColor: "#3f7a52", obstacleKind: "bush", cloudColor: "#ffffff", birds: true,
    icon: Mountain,
  },
  {
    name: "Snow",
    hillsFar: "#d8e6f0", hillsNear: "#b9d2e3", ground: "#e8f1f8", groundTop: "#ffffff",
    obstacleColor: "#9fb8c9", obstacleKind: "crystal", cloudColor: "#eef7ff", birds: false,
    icon: Snowflake,
  },
  {
    name: "Forest",
    hillsFar: "#3f6b4a", hillsNear: "#2a4f33", ground: "#1f3a26", groundTop: "#2c4a32",
    obstacleColor: "#15301c", obstacleKind: "pine", cloudColor: "#dfe9df", birds: true,
    icon: TreePine,
  },
  {
    name: "Sea",
    hillsFar: "#6fcfd8", hillsNear: "#3fb3c2", ground: "#1e7a8c", groundTop: "#2a94a8",
    obstacleColor: "#155a68", obstacleKind: "wave", cloudColor: "#ffffff", birds: true,
    icon: Waves,
  },
];

const CYCLE_MS = 5 * 60 * 1000;

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}
function hexToRgb(hex: string) {
  const v = hex.replace("#", "");
  const n = parseInt(v, 16);
  return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
}
function mixColor(c1: string, c2: string, t: number) {
  const a = hexToRgb(c1);
  const b = hexToRgb(c2);
  return `rgb(${Math.round(lerp(a.r, b.r, t))},${Math.round(lerp(a.g, b.g, t))},${Math.round(lerp(a.b, b.b, t))})`;
}
function shade(hex: string, factor: number) {
  const { r, g, b } = hexToRgb(hex);
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v * factor)));
  return `rgb(${clamp(r)},${clamp(g)},${clamp(b)})`;
}

export default function LivingBackground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [timeLabel, setTimeLabel] = useState(TIME_THEMES[0].name);
  const [biomeIdx, setBiomeIdx] = useState(0);
  const biomeIdxRef = useRef(0);
  // scrollProgressRef drives time-of-day: 0 at top of page (morning), 1 at bottom (night)
  const scrollProgressRef = useRef(0);

  useEffect(() => { biomeIdxRef.current = biomeIdx; }, [biomeIdx]);

  const nextBiome = useCallback(() => {
    setBiomeIdx((i) => (i + 1) % BIOMES.length);
  }, []);

  // biome auto-cycles on its own timer; time-of-day is driven entirely by scroll position
  useEffect(() => {
    const t2 = setInterval(nextBiome, CYCLE_MS);
    return () => { clearInterval(t2); };
  }, [nextBiome]);

  useEffect(() => {
    const updateScrollProgress = () => {
      const doc = document.documentElement;
      const scrollable = doc.scrollHeight - doc.clientHeight;
      const progress = scrollable > 0 ? Math.min(1, Math.max(0, window.scrollY / scrollable)) : 0;
      scrollProgressRef.current = progress;
      const idx = Math.min(TIME_THEMES.length - 1, Math.floor(progress * TIME_THEMES.length));
      setTimeLabel(TIME_THEMES[idx].name);
    };
    updateScrollProgress();
    window.addEventListener("scroll", updateScrollProgress, { passive: true });
    window.addEventListener("resize", updateScrollProgress);
    return () => {
      window.removeEventListener("scroll", updateScrollProgress);
      window.removeEventListener("resize", updateScrollProgress);
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let w = (canvas.width = window.innerWidth);
    let h = (canvas.height = window.innerHeight);

    const stars = Array.from({ length: 90 }, () => ({
      x: Math.random(), y: Math.random() * 0.6, r: Math.random() * 1.4 + 0.3, twinkle: Math.random() * Math.PI * 2,
    }));

    const clouds = Array.from({ length: 6 }, (_, i) => ({
      baseX: i * 320 + Math.random() * 150,
      y: 0.08 + Math.random() * 0.22,
      scale: 0.7 + Math.random() * 0.8,
      speed: 0.15 + Math.random() * 0.15,
    }));

    const birds = Array.from({ length: 4 }, (_, i) => ({
      baseX: i * 260 + Math.random() * 120,
      y: 0.18 + Math.random() * 0.15,
      speed: 0.6 + Math.random() * 0.3,
      flap: Math.random() * Math.PI * 2,
    }));

    const obstacles = Array.from({ length: 10 }, (_, i) => ({
      baseX: i * 220 + Math.random() * 100,
      scale: 0.7 + Math.random() * 0.6,
      variant: Math.floor(Math.random() * 3),
    }));

    let worldX = 0;
    let legPhase = 0;
    let animationFrameId: number;

    const handleResize = () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    };
    window.addEventListener("resize", handleResize);

    function drawEmployee(x: number, y: number, phase: number) {
      ctx!.save();
      ctx!.translate(x, y);
      const bob = Math.sin(phase * 2) * 2;
      ctx!.translate(0, bob);

      const legSwing = Math.sin(phase * 6) * 7;
      const armSwing = Math.sin(phase * 6 + Math.PI) * 5;

      // back arm (behind body, swings opposite)
      ctx!.strokeStyle = "#f2c39c";
      ctx!.lineWidth = 3;
      ctx!.lineCap = "round";
      ctx!.beginPath();
      ctx!.moveTo(6, -16);
      ctx!.lineTo(6 - armSwing * 0.4, -16 + 8 + Math.abs(armSwing) * 0.3);
      ctx!.stroke();

      // legs — dark trousers
      ctx!.fillStyle = "#2b2f3a";
      ctx!.fillRect(-6, -4, 5, 10 + legSwing * 0.4);
      ctx!.fillRect(1, -4, 5, 10 - legSwing * 0.4);
      // shoes
      ctx!.fillStyle = "#15171c";
      ctx!.fillRect(-7, 5 + legSwing * 0.4, 6, 3);
      ctx!.fillRect(0, 5 - legSwing * 0.4, 6, 3);

      // bag (messenger bag on the back/hip, drawn before torso so strap tucks under arm)
      ctx!.fillStyle = "#7a4a2b";
      ctx!.fillRect(5, -14, 9, 11);
      ctx!.fillStyle = "#5e3820";
      ctx!.fillRect(5, -14, 9, 3);
      ctx!.strokeStyle = "#5e3820";
      ctx!.lineWidth = 1.5;
      ctx!.beginPath();
      ctx!.moveTo(9, -14);
      ctx!.lineTo(2, -24);
      ctx!.stroke();

      // torso — dress shirt (light blue)
      ctx!.fillStyle = "#dbe6f0";
      ctx!.fillRect(-7, -19, 14, 16);

      // blazer/vest sides (dark navy), leaving shirt visible at center for tie
      ctx!.fillStyle = "#28344a";
      ctx!.fillRect(-7, -19, 4, 16);
      ctx!.fillRect(3, -19, 4, 16);

      // necktie — red, from collar down center of shirt
      ctx!.fillStyle = "#b5342f";
      ctx!.beginPath();
      ctx!.moveTo(-2, -18);
      ctx!.lineTo(2, -18);
      ctx!.lineTo(1.5, -6);
      ctx!.lineTo(0, -3);
      ctx!.lineTo(-1.5, -6);
      ctx!.closePath();
      ctx!.fill();

      // collar
      ctx!.fillStyle = "#f3f7fb";
      ctx!.beginPath();
      ctx!.moveTo(-3, -19);
      ctx!.lineTo(0, -16);
      ctx!.lineTo(3, -19);
      ctx!.closePath();
      ctx!.fill();

      // front arm (swings forward)
      ctx!.strokeStyle = "#28344a";
      ctx!.lineWidth = 3.5;
      ctx!.lineCap = "round";
      ctx!.beginPath();
      ctx!.moveTo(-6, -16);
      ctx!.lineTo(-6 + armSwing * 0.5, -16 + 8 + Math.abs(armSwing) * 0.3);
      ctx!.stroke();
      // hand
      ctx!.fillStyle = "#f2c39c";
      ctx!.beginPath();
      ctx!.arc(-6 + armSwing * 0.5, -8 + Math.abs(armSwing) * 0.3, 1.8, 0, Math.PI * 2);
      ctx!.fill();

      // head
      ctx!.fillStyle = "#f2c39c";
      ctx!.beginPath();
      ctx!.arc(0, -24, 5.5, 0, Math.PI * 2);
      ctx!.fill();
      // hair
      ctx!.fillStyle = "#2b2016";
      ctx!.beginPath();
      ctx!.arc(0, -26.5, 5.2, Math.PI, Math.PI * 2);
      ctx!.fill();

      ctx!.restore();
    }

    function drawObstacle(x: number, groundY: number, kind: Biome["obstacleKind"], scale: number, color: string) {
      ctx!.save();
      ctx!.translate(x, groundY);
      ctx!.fillStyle = color;
      if (kind === "bush") {
        ctx!.beginPath();
        ctx!.ellipse(0, 0, 22 * scale, 14 * scale, 0, 0, Math.PI * 2);
        ctx!.fill();
      } else if (kind === "pine") {
        for (let i = 0; i < 3; i++) {
          ctx!.beginPath();
          ctx!.moveTo(-14 * scale, -i * 12 * scale);
          ctx!.lineTo(0, -(i + 1) * 16 * scale);
          ctx!.lineTo(14 * scale, -i * 12 * scale);
          ctx!.closePath();
          ctx!.fill();
        }
        ctx!.fillRect(-3 * scale, 0, 6 * scale, 4 * scale);
      } else if (kind === "crystal") {
        ctx!.beginPath();
        ctx!.moveTo(-10 * scale, 0);
        ctx!.lineTo(-4 * scale, -34 * scale);
        ctx!.lineTo(4 * scale, -38 * scale);
        ctx!.lineTo(10 * scale, 0);
        ctx!.closePath();
        ctx!.fill();
        ctx!.globalAlpha = 0.5;
        ctx!.fillStyle = "#ffffff";
        ctx!.beginPath();
        ctx!.moveTo(-2 * scale, -5 * scale);
        ctx!.lineTo(0, -32 * scale);
        ctx!.lineTo(3 * scale, -8 * scale);
        ctx!.closePath();
        ctx!.fill();
        ctx!.globalAlpha = 1;
      } else {
        // wave crest (sea biome foreground ripple)
        ctx!.beginPath();
        ctx!.moveTo(-18 * scale, 0);
        ctx!.quadraticCurveTo(0, -14 * scale, 18 * scale, 0);
        ctx!.quadraticCurveTo(0, 6 * scale, -18 * scale, 0);
        ctx!.fill();
      }
      ctx!.restore();
    }

    function drawCloud(x: number, y: number, scale: number, color: string) {
      ctx!.save();
      ctx!.translate(x, y);
      ctx!.fillStyle = color;
      ctx!.globalAlpha = 0.85;
      ctx!.beginPath();
      ctx!.ellipse(0, 0, 26 * scale, 14 * scale, 0, 0, Math.PI * 2);
      ctx!.ellipse(20 * scale, 4 * scale, 18 * scale, 11 * scale, 0, 0, Math.PI * 2);
      ctx!.ellipse(-20 * scale, 4 * scale, 18 * scale, 11 * scale, 0, 0, Math.PI * 2);
      ctx!.fill();
      ctx!.globalAlpha = 1;
      ctx!.restore();
    }

    function drawBird(x: number, y: number, flap: number, color: string) {
      ctx!.save();
      ctx!.translate(x, y);
      ctx!.strokeStyle = color;
      ctx!.lineWidth = 2;
      ctx!.lineCap = "round";
      const wing = Math.sin(flap) * 6;
      ctx!.beginPath();
      ctx!.moveTo(-8, 0);
      ctx!.quadraticCurveTo(-4, -wing, 0, 0);
      ctx!.quadraticCurveTo(4, -wing, 8, 0);
      ctx!.stroke();
      ctx!.restore();
    }

    function render(now: number) {
      ctx!.clearRect(0, 0, w, h);

      const biomeIdx = biomeIdxRef.current;
      const biome = BIOMES[biomeIdx];

      // map continuous scroll progress (0=top/morning, 1=bottom/night) across the 4 time themes
      const span = (TIME_THEMES.length - 1) * scrollProgressRef.current;
      const timeIdx = Math.min(TIME_THEMES.length - 2, Math.floor(span));
      const localT = span - timeIdx;
      const tCur = TIME_THEMES[timeIdx];
      const tNext = TIME_THEMES[timeIdx + 1] ?? TIME_THEMES[timeIdx];
      const fadeT = localT;
      const timeT = scrollProgressRef.current;

      const skyTop = fadeT > 0 ? mixColor(tCur.sky[0], tNext.sky[0], fadeT) : tCur.sky[0];
      const skyBottom = fadeT > 0 ? mixColor(tCur.sky[1], tNext.sky[1], fadeT) : tCur.sky[1];
      const lightness = fadeT > 0 ? lerp(tCur.lightness, tNext.lightness, fadeT) : tCur.lightness;
      const starAlpha = fadeT > 0 ? lerp(tCur.starsVisible, tNext.starsVisible, fadeT) : tCur.starsVisible;
      const sunColor = fadeT > 0 ? mixColor(tCur.sunMoon.color, tNext.sunMoon.color, fadeT) : tCur.sunMoon.color;

      // sky
      const grad = ctx!.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, skyTop);
      grad.addColorStop(1, skyBottom);
      ctx!.fillStyle = grad;
      ctx!.fillRect(0, 0, w, h);

      // stars
      if (starAlpha > 0.01) {
        stars.forEach((s) => {
          const twinkle = 0.5 + 0.5 * Math.sin(now / 600 + s.twinkle);
          ctx!.globalAlpha = starAlpha * twinkle * 0.8;
          ctx!.fillStyle = "#ffffff";
          ctx!.beginPath();
          ctx!.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
          ctx!.fill();
        });
        ctx!.globalAlpha = 1;
      }

      // sun/moon arc
      const arcX = lerp(w * 0.1, w * 0.9, timeT);
      const arcY = h * 0.2 + Math.sin(timeT * Math.PI) * -h * 0.07;
      const sunGrad = ctx!.createRadialGradient(arcX, arcY, 0, arcX, arcY, 70);
      sunGrad.addColorStop(0, tCur.sunMoon.glow);
      sunGrad.addColorStop(1, "rgba(0,0,0,0)");
      ctx!.fillStyle = sunGrad;
      ctx!.fillRect(arcX - 70, arcY - 70, 140, 140);
      ctx!.fillStyle = sunColor;
      ctx!.beginPath();
      ctx!.arc(arcX, arcY, 22, 0, Math.PI * 2);
      ctx!.fill();

      // clouds (parallax, biome-tinted)
      clouds.forEach((c) => {
        const span = w + 400;
        let x = (c.baseX - worldX * c.speed) % span;
        if (x < -100) x += span;
        drawCloud(x, c.y * h, c.scale, biome.cloudColor);
      });

      // birds
      if (biome.birds) {
        birds.forEach((b) => {
          const span = w + 300;
          let x = (b.baseX - worldX * b.speed * 1.3) % span;
          if (x < -50) x += span;
          drawBird(x, b.y * h, now / 150 + b.flap, lightness > 0.7 ? "#2a2a2a" : "#cfd8e8");
        });
      }

      const groundY = h * 0.82;

      // far hills
      ctx!.fillStyle = shade(biome.hillsFar, lightness);
      const farOffset = (worldX * 0.2) % (w / 2);
      ctx!.beginPath();
      ctx!.moveTo(-farOffset, groundY);
      for (let x = -farOffset; x < w + 200; x += 150) {
        ctx!.quadraticCurveTo(x + 75, groundY - 70, x + 150, groundY);
      }
      ctx!.lineTo(w, h);
      ctx!.lineTo(0, h);
      ctx!.closePath();
      ctx!.fill();

      // near hills
      ctx!.fillStyle = shade(biome.hillsNear, lightness);
      const nearOffset = (worldX * 0.5) % (w / 2);
      ctx!.beginPath();
      ctx!.moveTo(-nearOffset, groundY + 20);
      for (let x = -nearOffset; x < w + 200; x += 180) {
        ctx!.quadraticCurveTo(x + 90, groundY - 35, x + 180, groundY + 20);
      }
      ctx!.lineTo(w, h);
      ctx!.lineTo(0, h);
      ctx!.closePath();
      ctx!.fill();

      // ground
      ctx!.fillStyle = shade(biome.ground, lightness);
      ctx!.fillRect(0, groundY, w, h - groundY);
      ctx!.fillStyle = shade(biome.groundTop, lightness);
      ctx!.fillRect(0, groundY, w, 6);

      // obstacles
      const obstacleColor = shade(biome.obstacleColor, lightness);
      obstacles.forEach((o) => {
        const span = 220 * obstacles.length;
        let x = (o.baseX - worldX * 1.1) % span;
        if (x < -100) x += span;
        if (x > w + 100) x -= span;
        drawObstacle(x, groundY + 4, biome.obstacleKind, o.scale, obstacleColor);
      });

      // employee character
      drawEmployee(w * 0.22, groundY, legPhase);

      if (!prefersReducedMotion) {
        worldX += 1.4;
        legPhase += 0.045;
      }

      animationFrameId = requestAnimationFrame(render);
    }

    animationFrameId = requestAnimationFrame(render);

    return () => {
      window.removeEventListener("resize", handleResize);
      cancelAnimationFrame(animationFrameId);
    };
  }, []);

  const currentBiome = BIOMES[biomeIdx];
  const BiomeIcon = currentBiome.icon;

  return (
    <>
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        onClick={nextBiome}
        className="fixed inset-0 -z-10 h-full w-full cursor-pointer opacity-[0.4] dark:opacity-[0.5]"
      />
      <div className="fixed bottom-4 left-4 z-40 flex items-center gap-2">
        <button
          onClick={nextBiome}
          className="flex items-center gap-1.5 rounded-full border border-border bg-card/70 px-3 py-1.5 text-xs font-code text-muted-foreground backdrop-blur transition-colors hover:border-primary/50 hover:text-foreground"
          aria-label="Change biome"
        >
          <BiomeIcon className="h-3.5 w-3.5" />
          {currentBiome.name}
        </button>
        <span className="rounded-full border border-border bg-card/70 px-3 py-1.5 text-xs font-code text-muted-foreground backdrop-blur">
          {timeLabel}
        </span>
      </div>
    </>
  );
}
