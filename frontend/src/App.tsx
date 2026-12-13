import { useEffect, useRef, useState } from "react";

const TOP_WORD = "VORTEX".split("");
const UNDER_WORD = "VISION".split("");

const NAV_ITEMS = [
  { id: "teams", label: "TEAMS" },
  { id: "matches", label: "MATCHES" },
  { id: "planner", label: "PLANNER" },
] as const;

type NavId = (typeof NAV_ITEMS)[number]["id"];

// Shared seeded 3D Perlin noise for the obsidian & white glassy header swirl
const PERM = (() => {
  const perm = new Uint8Array(512);
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  for (let i = 0; i < 512; i++) perm[i] = p[i & 255];
  return perm;
})();

const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const lerp = (a: number, b: number, t: number) => a + t * (b - a);
const grad3 = (hash: number, x: number, y: number, z: number) => {
  const h = hash & 15;
  const u = h < 8 ? x : y;
  const v = h < 4 ? y : h === 12 || h === 14 ? x : z;
  return ((h & 1) === 0 ? u : -u) + ((h & 2) === 0 ? v : -v);
};

function noise3D(x: number, y: number, z: number): number {
  const X = Math.floor(x) & 255;
  const Y = Math.floor(y) & 255;
  const Z = Math.floor(z) & 255;

  const xf = x - Math.floor(x);
  const yf = y - Math.floor(y);
  const zf = z - Math.floor(z);

  const u = fade(xf);
  const v = fade(yf);
  const w = fade(zf);

  const A = PERM[X] + Y;
  const AA = PERM[A] + Z;
  const AB = PERM[A + 1] + Z;
  const B = PERM[X + 1] + Y;
  const BA = PERM[B] + Z;
  const BB = PERM[B + 1] + Z;

  return lerp(
    lerp(
      lerp(grad3(PERM[AA], xf, yf, zf), grad3(PERM[BA], xf - 1, yf, zf), u),
      lerp(
        grad3(PERM[AB], xf, yf - 1, zf),
        grad3(PERM[BB], xf - 1, yf - 1, zf),
        u
      ),
      v
    ),
    lerp(
      lerp(
        grad3(PERM[AA + 1], xf, yf, zf - 1),
        grad3(PERM[BA + 1], xf - 1, yf, zf - 1),
        u
      ),
      lerp(
        grad3(PERM[AB + 1], xf, yf - 1, zf - 1),
        grad3(PERM[BB + 1], xf - 1, yf - 1, zf - 1),
        u
      ),
      v
    ),
    w
  );
}

interface AmbientEmeraldLight {
  baseX: number;
  baseY: number;
  orbitX: number;
  orbitY: number;
  radiusBase: number;
  radiusSwing: number;
  speedX: number;
  speedY: number;
  driftRate: number;
  pulseSpeed: number;
  phase: number;
  rgb: [number, number, number];
  maxAlpha: number;
}

function ProximityEmeraldGridBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const TILE = 128;
    let width = 0;
    let height = 0;
    let dpr = 1;

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };

    resize();

    // Muted, deep forest-emerald palette (less bright, richer shadows)
    const palette: Array<[number, number, number]> = [
      [8, 110, 74],   // Muted dark emerald
      [5, 88, 60],    // Deep forest emerald
      [10, 122, 86],  // Subdued emerald
      [4, 72, 52],    // Very dark pine-emerald
    ];

    const ambientLights: AmbientEmeraldLight[] = Array.from(
      { length: 8 },
      (_, i) => ({
        baseX: 0.1 + Math.random() * 0.8,
        baseY: 0.1 + Math.random() * 0.8,
        orbitX: 0.22 + Math.random() * 0.22,
        orbitY: 0.22 + Math.random() * 0.22,
        radiusBase: 0.26 + Math.random() * 0.18,
        radiusSwing: 0.08 + Math.random() * 0.1,
        speedX: 0.55 + Math.random() * 0.55,
        speedY: 0.48 + Math.random() * 0.55,
        driftRate: 0.22 + Math.random() * 0.25,
        pulseSpeed: 0.85 + Math.random() * 0.9,
        phase: Math.random() * Math.PI * 2,
        rgb: palette[i % palette.length],
        maxAlpha: 0.09 + Math.random() * 0.06,
      })
    );

    let targetX = width * 0.5;
    let targetY = height * 0.5;
    let smoothX = targetX;
    let smoothY = targetY;
    let hoverIntensity = 0;
    let pointerInWindow = false;

    const pulses: Array<{ x: number; y: number; radius: number; alpha: number }> =
      [];

    const onMouseMove = (e: MouseEvent) => {
      targetX = e.clientX;
      targetY = e.clientY;
      if (!pointerInWindow) {
        smoothX = targetX;
        smoothY = targetY;
        pointerInWindow = true;
      }
    };

    const onMouseLeave = () => {
      pointerInWindow = false;
    };

    const onMouseDown = (e: MouseEvent) => {
      pulses.push({
        x: e.clientX,
        y: e.clientY + window.scrollY,
        radius: 0,
        alpha: 0.45,
      });
    };

    window.addEventListener("resize", resize);
    window.addEventListener("mousemove", onMouseMove, { passive: true });
    document.addEventListener("mouseleave", onMouseLeave);
    window.addEventListener("mousedown", onMouseDown, { passive: true });

    let rafId = 0;

    const render = (now: number) => {
      rafId = requestAnimationFrame(render);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Deeper, muted dark emerald base
      const t = now * 0.001;
      const bgShiftX = 0.5 + Math.sin(t * 0.25) * 0.18;
      const bgShiftY = 0.42 + Math.cos(t * 0.21) * 0.16;

      const bgGrad = ctx.createRadialGradient(
        width * bgShiftX,
        height * bgShiftY,
        30,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.9
      );
      bgGrad.addColorStop(0, "#03150d");
      bgGrad.addColorStop(0.55, "#010c07");
      bgGrad.addColorStop(1, "#000603");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // Continuously sweeping & morphing emerald light pockets over time
      const diag = Math.hypot(width, height);
      const scrollY = window.scrollY;

      for (let i = 0; i < ambientLights.length; i++) {
        const light = ambientLights[i];
        const slowAngle = t * light.driftRate + light.phase;

        const centerX = light.baseX + Math.cos(slowAngle) * 0.18;
        const centerY = light.baseY + Math.sin(slowAngle * 0.85) * 0.18;

        const rawX =
          centerX +
          Math.sin(t * light.speedX + light.phase) * light.orbitX +
          Math.sin(t * light.speedX * 1.7 + light.phase * 2.1) * 0.08;
        const rawY =
          centerY +
          Math.cos(t * light.speedY + light.phase * 1.3) * light.orbitY +
          Math.cos(t * light.speedY * 1.5 + light.phase * 0.7) * 0.08;

        // Wrap smoothly across [0, 1] with margin so lights travel across the whole screen
        const wrappedX = (((rawX + 0.15) % 1.3) + 1.3) % 1.3 - 0.15;
        const rawScreenY =
          ((((rawY + 0.15) % 1.3) + 1.3) % 1.3 - 0.15) * height -
          scrollY * 0.15;
        const wrappedY = (((rawScreenY + 160) % (height + 320)) + (height + 320)) % (height + 320) - 160;

        const lx = wrappedX * width;
        const ly = wrappedY;

        // Stronger intensity & radius modulation over time
        const waveA = 0.5 + 0.5 * Math.sin(t * light.pulseSpeed + light.phase);
        const waveB = 0.5 + 0.5 * Math.cos(t * (light.pulseSpeed * 0.63) - light.phase);
        const modulation = 0.25 + 0.75 * (waveA * 0.65 + waveB * 0.35);

        const alpha = light.maxAlpha * modulation;
        const r = (light.radiusBase + (waveA - 0.5) * 2 * light.radiusSwing) * diag;

        const [cr, cg, cb] = light.rgb;
        const lightGrad = ctx.createRadialGradient(lx, ly, 0, lx, ly, r);
        lightGrad.addColorStop(
          0,
          `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(3)})`
        );
        lightGrad.addColorStop(
          0.5,
          `rgba(${cr}, ${cg}, ${cb}, ${(alpha * 0.32).toFixed(3)})`
        );
        lightGrad.addColorStop(1, `rgba(${cr}, ${cg}, ${cb}, 0)`);

        ctx.fillStyle = lightGrad;
        ctx.fillRect(0, 0, width, height);
      }

      const originX = Math.floor((width % TILE) / 2);
      const startCol = Math.floor(-originX / TILE) - 1;
      const endCol = Math.ceil((width - originX) / TILE) + 1;

      const startRow = Math.floor(scrollY / TILE) - 1;
      const endRow = Math.ceil((scrollY + height) / TILE) + 1;

      smoothX += (targetX - smoothX) * 0.18;
      smoothY += (targetY - smoothY) * 0.18;
      const targetIntensity = pointerInWindow ? 1 : 0;
      hoverIntensity += (targetIntensity - hoverIntensity) * 0.09;

      // 1. Default edges match the dark emerald interior unless hovered over
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(8, 110, 74, 0.04)";
      ctx.beginPath();
      for (let c = startCol; c <= endCol; c++) {
        const x = originX + c * TILE + 0.5;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let r = startRow; r <= endRow; r++) {
        const y = r * TILE - scrollY + 0.5;
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();

      // 2. Edge-only proximity illumination around cursor (subdued emerald, no infill)
      if (hoverIntensity > 0.005) {
        const radius = 260;

        const lineGrad = ctx.createRadialGradient(
          smoothX,
          smoothY,
          0,
          smoothX,
          smoothY,
          radius
        );
        lineGrad.addColorStop(
          0,
          `rgba(52, 211, 153, ${(0.52 * hoverIntensity).toFixed(3)})`
        );
        lineGrad.addColorStop(
          0.45,
          `rgba(16, 185, 129, ${(0.28 * hoverIntensity).toFixed(3)})`
        );
        lineGrad.addColorStop(
          0.8,
          `rgba(5, 150, 105, ${(0.09 * hoverIntensity).toFixed(3)})`
        );
        lineGrad.addColorStop(1, "rgba(5, 150, 105, 0)");

        ctx.strokeStyle = lineGrad;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        const minC = Math.floor((smoothX - radius - originX) / TILE);
        const maxC = Math.ceil((smoothX + radius - originX) / TILE);
        const minR = Math.floor((smoothY + scrollY - radius) / TILE);
        const maxR = Math.ceil((smoothY + scrollY + radius) / TILE);

        for (let c = minC; c <= maxC; c++) {
          const x = originX + c * TILE + 0.5;
          ctx.moveTo(x, Math.max(0, smoothY - radius));
          ctx.lineTo(x, Math.min(height, smoothY + radius));
        }
        for (let r = minR; r <= maxR; r++) {
          const y = r * TILE - scrollY + 0.5;
          ctx.moveTo(Math.max(0, smoothX - radius), y);
          ctx.lineTo(Math.min(width, smoothX + radius), y);
        }
        ctx.stroke();
      }

      // 3. Edge-only click ripple across gridlines
      for (let i = pulses.length - 1; i >= 0; i--) {
        const p = pulses[i];
        p.radius += 12;
        p.alpha *= 0.94;

        const screenPy = p.y - scrollY;
        const ringWidth = 75;
        const innerR = Math.max(0, p.radius - ringWidth);
        const outerR = p.radius + ringWidth;

        const ringGrad = ctx.createRadialGradient(
          p.x,
          screenPy,
          innerR,
          p.x,
          screenPy,
          outerR
        );
        ringGrad.addColorStop(0, "rgba(16, 185, 129, 0)");
        ringGrad.addColorStop(0.5, `rgba(16, 185, 129, ${p.alpha})`);
        ringGrad.addColorStop(1, "rgba(16, 185, 129, 0)");

        ctx.strokeStyle = ringGrad;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        const minC = Math.floor((p.x - outerR - originX) / TILE);
        const maxC = Math.ceil((p.x + outerR - originX) / TILE);
        const minR = Math.floor((p.y - outerR) / TILE);
        const maxR = Math.ceil((p.y + outerR) / TILE);

        for (let c = minC; c <= maxC; c++) {
          const x = originX + c * TILE + 0.5;
          ctx.moveTo(x, Math.max(0, screenPy - outerR));
          ctx.lineTo(x, Math.min(height, screenPy + outerR));
        }
        for (let r = minR; r <= maxR; r++) {
          const y = r * TILE - scrollY + 0.5;
          ctx.moveTo(Math.max(0, p.x - outerR), y);
          ctx.lineTo(Math.min(width, p.x + outerR), y);
        }
        ctx.stroke();

        if (p.alpha < 0.015) {
          pulses.splice(i, 1);
        }
      }
    };

    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseleave", onMouseLeave);
      window.removeEventListener("mousedown", onMouseDown);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0"
    />
  );
}

function SwirlRenderBackground({ hovered }: { hovered: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hoveredRef = useRef(hovered);

  useEffect(() => {
    hoveredRef.current = hovered;
  }, [hovered]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const width = 360;
    const height = 220;
    canvas.width = width;
    canvas.height = height;

    const imgData = ctx.createImageData(width, height);
    const data = imgData.data;

    const scale = 0.012;
    const bandFreq = 7.2;

    let phase = Math.random() * 100;
    let hoverBlend = 0;
    let lastDraw = 0;
    let rafId = 0;

    const renderFrame = (now: number) => {
      rafId = requestAnimationFrame(renderFrame);
      if (now - lastDraw < 50) return;
      lastDraw = now;

      const targetHover = hoveredRef.current ? 1 : 0;
      hoverBlend += (targetHover - hoverBlend) * 0.1;
      phase += 0.0036 + hoverBlend * 0.0024;

      const warpAmp1 = 0.88 + hoverBlend * 0.16;
      const warpAmp2 = 0.58 + hoverBlend * 0.12;
      const causticBoost = 52 + hoverBlend * 18;

      const baseR = 6;
      const baseG = 7;
      const baseB = 10;

      for (let y = 0; y < height; y++) {
        const ny = y * scale;
        const vy = (y - height * 0.5) / (height * 0.5);

        for (let x = 0; x < width; x++) {
          const nx = x * scale;
          const vx = (x - width * 0.5) / (width * 0.5);

          const w1x = noise3D(nx + 2.4, ny + 6.1, phase) * warpAmp1;
          const w1y = noise3D(nx + 7.9, ny + 1.3, phase + 11.3) * warpAmp1;
          const w2x =
            noise3D(nx + w1x * 1.15 + 4.2, ny + w1y * 1.15 + 8.7, phase * 0.8) *
            warpAmp2;
          const w2y =
            noise3D(nx + w1x * 1.15 + 9.1, ny + w1y * 1.15 + 3.5, phase * 0.8) *
            warpAmp2;

          const field =
            noise3D(nx + w1x + w2x, ny + w1y + w2y, phase * 0.65) * 0.78 +
            noise3D((nx + w2x) * 1.9, (ny + w2y) * 1.9, phase * 0.9) * 0.22;

          const wave = 0.5 + 0.5 * Math.sin(field * Math.PI * bandFreq);
          const body = wave * wave * (3 - 2 * wave);
          const caustic = Math.pow(wave, 3.4);

          const falloff = Math.max(
            0.68,
            1 - 0.18 * (vx * vx * 0.4 + vy * vy * 0.4)
          );
          const lum = (body * 52 + caustic * causticBoost) * falloff;

          const idx = (y * width + x) * 4;
          data[idx] = Math.max(0, Math.min(255, baseR + lum * 0.98));
          data[idx + 1] = Math.max(0, Math.min(255, baseG + lum * 1.0));
          data[idx + 2] = Math.max(
            0,
            Math.min(255, baseB + lum * (1.05 + hoverBlend * 0.03))
          );
          data[idx + 3] = 255;
        }
      }

      ctx.putImageData(imgData, 0, 0);
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      <canvas
        ref={canvasRef}
        className={`h-full w-full object-cover transition-all duration-700 ease-out ${hovered
            ? "scale-[1.15] opacity-90 brightness-115 blur-[5px]"
            : "scale-[1.1] opacity-78 brightness-100 blur-[12px]"
          }`}
      />

      <div
        style={{
          background:
            "linear-gradient(125deg, rgba(255,255,255,0.12) 0%, rgba(255,255,255,0.03) 36%, rgba(0,0,0,0.2) 72%, rgba(255,255,255,0.06) 100%)",
          backgroundSize: "160% 160%",
          animation: "glassSheenDrift 12s ease-in-out infinite alternate",
          boxShadow: hovered
            ? "inset 0 1px 0 0 rgba(255,255,255,0.22), inset 0 -10px 22px -12px rgba(0,0,0,0.6)"
            : "inset 0 1px 0 0 rgba(255,255,255,0.12), inset 0 -10px 22px -12px rgba(0,0,0,0.7)",
        }}
        className={`absolute inset-0 transition-opacity duration-700 ease-out ${hovered ? "opacity-100" : "opacity-85"
          }`}
      />
    </div>
  );
}

function getShuffledDelays(): number[] {
  const steps = [0, 65, 130, 195, 260, 325];
  for (let i = steps.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [steps[i], steps[j]] = [steps[j], steps[i]];
  }
  return steps;
}

export default function App() {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [headerHovered, setHeaderHovered] = useState(false);
  const [showVision, setShowVision] = useState(false);
  const [navOpen, setNavOpen] = useState(false);
  const [activeNav, setActiveNav] = useState<NavId | null>(null);
  const [delays, setDelays] = useState<number[]>([180, 0, 240, 60, 300, 120]);

  // Switch only triggers on hover-on when the top bar is collapsed
  const handleTitleMouseEnter = () => {
    if (navOpen) return;
    setDelays(getShuffledDelays());
    setShowVision((prev) => !prev);
  };

  const handleTitleClick = () => {
    if (!navOpen) {
      if (showVision) {
        // Ensure the last letter (N -> X) finishes flipping smoothly before X scales & turns green
        const nextDelays = getShuffledDelays();
        nextDelays[5] = Math.min(nextDelays[5], 130);
        setDelays(nextDelays);
        setShowVision(false);
      }
      setNavOpen(true);
    }
  };

  const handleCloseNav = (e: React.MouseEvent) => {
    e.stopPropagation();
    setNavOpen(false);
    setShowVision(false);
    setActiveNav(null);
  };

  return (
    <div className="relative flex min-h-screen flex-col bg-[#010c07] text-zinc-100">
      {/* Large Edge-Lit Deep Emerald Tile Background with Time-Evolving Ambient Light */}
      <ProximityEmeraldGridBackground />

      {/* Sticky Top Bar — Pure Obsidian & White with Upward Overscroll Bleed */}
      <header
        onMouseEnter={() => setHeaderHovered(true)}
        onMouseLeave={() => setHeaderHovered(false)}
        style={{ clipPath: "inset(-360px 0 0 0)" }}
        className={`sticky top-0 z-20 flex flex-col items-center justify-center border-b transition-[height,border-color] duration-500 ease-out ${navOpen ? "h-[25rem]" : "h-52"
          } ${headerHovered ? "border-emerald-500/20" : "border-emerald-600/15"}`}
      >
        <div
          className={`pointer-events-none absolute inset-x-0 -top-[360px] bottom-0 backdrop-blur-md transition-colors duration-500 ${headerHovered ? "bg-[#06070a]/82" : "bg-[#06070a]/75"
            }`}
        >
          <SwirlRenderBackground hovered={headerHovered} />
        </div>

        {/* Interactive VORTEX / VISION Title */}
        <div
          onMouseEnter={handleTitleMouseEnter}
          onClick={handleTitleClick}
          style={{ fontFamily: "'Cinzel', serif" }}
          className="relative z-10 flex cursor-pointer items-center pl-[0.7em] text-9xl font-bold tracking-[0.7em] uppercase select-none"
        >
          {TOP_WORD.map((char, idx) => {
            const isX = idx === 5;
            const isCloseTrigger = isX && navOpen;
            const isShrunkLetter = !isX && navOpen;
            const isHovered = hoveredIndex === idx;
            const isOtherHovered = hoveredIndex !== null && !isHovered;
            const duration = 0.46 + (idx % 3) * 0.06;
            const isFlipped = !navOpen && showVision;

            const letterAnimation = isCloseTrigger
              ? `activeXTremor ${isHovered ? 0.3 : 0.35}s ease-in-out infinite`
              : isHovered
                ? `microTremor ${duration}s ease-in-out infinite`
                : isOtherHovered
                  ? `microSympathy ${duration + 0.16}s ease-in-out infinite`
                  : "none";

            // Smooth, gradual scale (slowed down for X)
            const letterScale = isCloseTrigger
              ? "scale(1.4)"
              : isShrunkLetter
                ? "scale(0.93)"
                : "scale(1)";

            return (
              <span
                key={idx}
                onMouseEnter={() => setHoveredIndex(idx)}
                onMouseLeave={() => setHoveredIndex(null)}
                onClick={isCloseTrigger ? handleCloseNav : undefined}
                title={isCloseTrigger ? "Close navigation" : undefined}
                aria-label={isCloseTrigger ? "Close navigation" : undefined}
                style={{
                  perspective: "900px",
                  transform: letterScale,
                  transition: isX
                    ? "transform 680ms cubic-bezier(0.22, 1, 0.36, 1)"
                    : "transform 500ms cubic-bezier(0.22, 1, 0.36, 1)",
                  transitionDelay: isCloseTrigger ? "140ms" : "0ms",
                  transformOrigin: "center center",
                }}
                className="relative inline-block"
              >
                <span
                  style={{
                    animation: letterAnimation,
                    animationDelay: `-${idx * 130}ms`,
                    transformOrigin: "center center",
                  }}
                  className="inline-block"
                >
                  <span
                    style={{
                      transformStyle: "preserve-3d",
                      transform: isFlipped ? "rotateX(180deg)" : "rotateX(0deg)",
                      transition: "transform 540ms cubic-bezier(0.22, 1, 0.36, 1)",
                      transitionDelay: `${delays[idx]}ms`,
                    }}
                    className="relative inline-grid place-items-center"
                  >
                    {/* Front: VORTEX */}
                    <span
                      style={{
                        backfaceVisibility: "hidden",
                        transitionProperty: "color",
                        transitionDuration: "520ms",
                        transitionDelay: isCloseTrigger ? "160ms" : "0ms",
                      }}
                      className={`col-start-1 row-start-1 ${isCloseTrigger
                          ? "text-[#147a43] drop-shadow-[0_2px_14px_rgba(0,0,0,0.85)] hover:text-[#199453]"
                          : "text-zinc-100 drop-shadow-[0_2px_16px_rgba(0,0,0,0.65)]"
                        }`}
                    >
                      {char}
                    </span>

                    {/* Back: VISION */}
                    <span
                      style={{
                        backfaceVisibility: "hidden",
                        transform: "rotateX(180deg)",
                        transitionProperty: "color",
                        transitionDuration: "520ms",
                        transitionDelay: isCloseTrigger ? "160ms" : "0ms",
                      }}
                      className={`col-start-1 row-start-1 ${isCloseTrigger
                          ? "text-[#147a43] drop-shadow-[0_2px_14px_rgba(0,0,0,0.85)]"
                          : "text-zinc-100 drop-shadow-[0_2px_16px_rgba(0,0,0,0.65)]"
                        }`}
                    >
                      {UNDER_WORD[idx]}
                    </span>
                  </span>
                </span>
              </span>
            );
          })}
        </div>

        {/* 3 Larger Vertical Clickable Navigation Titles in the Same Color as VORTEX */}
        <nav
          aria-label="Primary Navigation"
          style={{ fontFamily: "'Cinzel', serif" }}
          className={`relative z-10 flex flex-col items-center gap-4 overflow-hidden transition-all duration-500 ease-out ${navOpen
              ? "mt-7 max-h-60 translate-y-0 opacity-100"
              : "pointer-events-none mt-0 max-h-0 -translate-y-2 opacity-0"
            }`}
        >
          {NAV_ITEMS.map((item, idx) => {
            const isActive = activeNav === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveNav(item.id)}
                style={{
                  transitionDelay: navOpen ? `${140 + idx * 70}ms` : "0ms",
                }}
                className="group relative cursor-pointer py-1 pl-[0.42em] text-2xl font-bold tracking-[0.42em] text-zinc-100 uppercase drop-shadow-[0_2px_16px_rgba(0,0,0,0.65)] transition-transform duration-300 hover:scale-[1.03] sm:text-3xl"
              >
                {item.label}
                <span
                  className={`absolute right-0 bottom-0 left-0 h-[1px] bg-zinc-100 transition-all duration-300 ${isActive
                      ? "scale-x-100 opacity-90"
                      : "scale-x-0 opacity-0 group-hover:scale-x-100 group-hover:opacity-50"
                    }`}
                />
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Canvas with Centered Normal Rectangular See Scoreboard Button */}
      <main className="relative z-10 flex min-h-[160vh] flex-1 flex-col items-center">
        <div className="flex min-h-[calc(100vh-13rem)] w-full items-center justify-center px-6">
          <button
            type="button"
            style={{ fontFamily: "'Cinzel', serif" }}
            className="cursor-pointer rounded-none border border-emerald-600/30 bg-[#06070a]/92 px-14 py-6 pl-[calc(3.5rem+0.28em)] text-xl font-bold tracking-[0.28em] text-zinc-100 uppercase shadow-[0_10px_32px_rgba(0,0,0,0.65)] transition-colors duration-200 hover:border-zinc-100 hover:bg-zinc-100 hover:text-[#06070a] active:bg-zinc-300 sm:px-16 sm:py-7 sm:pl-[calc(4rem+0.28em)] sm:text-2xl"
          >
            <span className="pointer-events-none">See Scoreboard</span>
          </button>
        </div>
      </main>

      {/* Larger Bottom Bar with Downward Overscroll Bleed so Bottom Bounce Never Exposes Grid */}
      <footer
        style={{ clipPath: "inset(0 0 -360px 0)" }}
        className="relative z-20 h-16 border-t border-emerald-600/15"
      >
        <div className="pointer-events-none absolute inset-x-0 top-0 -bottom-[360px] bg-[#06070a] backdrop-blur-md" />
      </footer>

      <style>{`
        @keyframes microTremor {
          0%   { transform: translate(0px, 0px) rotate(0deg); }
          20%  { transform: translate(-0.55px, 0.35px) rotate(-0.32deg); }
          45%  { transform: translate(0.5px, -0.4px) rotate(0.28deg); }
          70%  { transform: translate(-0.35px, -0.35px) rotate(-0.22deg); }
          90%  { transform: translate(0.45px, 0.25px) rotate(0.25deg); }
          100% { transform: translate(0px, 0px) rotate(0deg); }
        }

        @keyframes activeXTremor {
          0%   { transform: translate(0px, 0px) rotate(0deg); }
          20%  { transform: translate(-1.35px, 0.85px) rotate(-0.82deg); }
          45%  { transform: translate(1.25px, -0.9px) rotate(0.76deg); }
          70%  { transform: translate(-0.95px, -0.8px) rotate(-0.62deg); }
          90%  { transform: translate(1.15px, 0.65px) rotate(0.7deg); }
          100% { transform: translate(0px, 0px) rotate(0deg); }
        }

        @keyframes microSympathy {
          0%   { transform: translate(0px, 0px) rotate(0deg); }
          25%  { transform: translate(-0.18px, 0.12px) rotate(-0.1deg); }
          55%  { transform: translate(0.16px, -0.12px) rotate(0.09deg); }
          80%  { transform: translate(-0.12px, -0.1px) rotate(-0.07deg); }
          100% { transform: translate(0px, 0px) rotate(0deg); }
        }

        @keyframes glassSheenDrift {
          0%   { background-position: 0% 20%; }
          100% { background-position: 100% 80%; }
        }
      `}</style>
    </div>
  );
}