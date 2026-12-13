import { useEffect, useRef, useState } from "react";

const TOP_WORD = "VORTEX".split("");
const UNDER_WORD = "VISION".split("");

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

    // Half-res buffer stays silky smooth at ~15fps while blurred
    const width = 360;
    const height = 120;
    canvas.width = width;
    canvas.height = height;

    // Seeded permutation table for randomized abstract flow on each load
    const perm = new Uint8Array(512);
    const p = new Uint8Array(256);
    for (let i = 0; i < 256; i++) p[i] = i;
    for (let i = 255; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [p[i], p[j]] = [p[j], p[i]];
    }
    for (let i = 0; i < 512; i++) perm[i] = p[i & 255];

    const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
    const lerp = (a: number, b: number, t: number) => a + t * (b - a);
    const grad3 = (hash: number, x: number, y: number, z: number) => {
      const h = hash & 15;
      const u = h < 8 ? x : y;
      const v = h < 4 ? y : h === 12 || h === 14 ? x : z;
      return ((h & 1) === 0 ? u : -u) + ((h & 2) === 0 ? v : -v);
    };

    const noise3D = (x: number, y: number, z: number) => {
      const X = Math.floor(x) & 255;
      const Y = Math.floor(y) & 255;
      const Z = Math.floor(z) & 255;

      const xf = x - Math.floor(x);
      const yf = y - Math.floor(y);
      const zf = z - Math.floor(z);

      const u = fade(xf);
      const v = fade(yf);
      const w = fade(zf);

      const A = perm[X] + Y;
      const AA = perm[A] + Z;
      const AB = perm[A + 1] + Z;
      const B = perm[X + 1] + Y;
      const BA = perm[B] + Z;
      const BB = perm[B + 1] + Z;

      return lerp(
        lerp(
          lerp(grad3(perm[AA], xf, yf, zf), grad3(perm[BA], xf - 1, yf, zf), u),
          lerp(
            grad3(perm[AB], xf, yf - 1, zf),
            grad3(perm[BB], xf - 1, yf - 1, zf),
            u
          ),
          v
        ),
        lerp(
          lerp(
            grad3(perm[AA + 1], xf, yf, zf - 1),
            grad3(perm[BA + 1], xf - 1, yf, zf - 1),
            u
          ),
          lerp(
            grad3(perm[AB + 1], xf, yf - 1, zf - 1),
            grad3(perm[BB + 1], xf - 1, yf - 1, zf - 1),
            u
          ),
          v
        ),
        w
      );
    };

    const imgData = ctx.createImageData(width, height);
    const data = imgData.data;

    const scale = 0.013;
    const bandFreq = 7.2;

    let phase = Math.random() * 100;
    let hoverBlend = 0;
    let lastDraw = 0;
    let rafId = 0;

    const renderFrame = (now: number) => {
      rafId = requestAnimationFrame(renderFrame);
      if (now - lastDraw < 66) return; // ~15fps for ultra-light CPU usage
      lastDraw = now;

      const targetHover = hoveredRef.current ? 1 : 0;
      hoverBlend += (targetHover - hoverBlend) * 0.08;

      // Very slow drift over time (~40s per unit), slightly livelier on hover
      phase += 0.0016 + hoverBlend * 0.0014;

      const warpAmp1 = 0.85 + hoverBlend * 0.14;
      const warpAmp2 = 0.55 + hoverBlend * 0.1;
      const causticBoost = 38 + hoverBlend * 12;

      for (let y = 0; y < height; y++) {
        const ny = y * scale;
        const vy = (y - height * 0.5) / (height * 0.5);

        for (let x = 0; x < width; x++) {
          const nx = x * scale;
          const vx = (x - width * 0.5) / (width * 0.5);

          // Double domain-warped 3D noise for slow liquid-glass evolution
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

          // Undulating glass density + caustic light crests
          const wave = 0.5 + 0.5 * Math.sin(field * Math.PI * bandFreq);
          const body = wave * wave * (3 - 2 * wave);
          const caustic = Math.pow(wave, 3.6);

          const falloff = Math.max(0.55, 1 - 0.28 * (vx * vx * 0.5 + vy * vy));
          const lum = (body * 44 + caustic * causticBoost) * falloff;

          const idx = (y * width + x) * 4;
          data[idx] = Math.max(0, Math.min(255, 9 + lum * 0.97));
          data[idx + 1] = Math.max(0, Math.min(255, 9 + lum * 0.99));
          data[idx + 2] = Math.max(0, Math.min(255, 11 + lum * (1.07 + hoverBlend * 0.04)));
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
      {/* Layer 1: Liquid-Glass Swirl (Blur Reduces & Focuses on Header Hover) */}
      <canvas
        ref={canvasRef}
        className={`h-full w-full object-cover transition-all duration-700 ease-out ${hovered
          ? "scale-[1.16] opacity-100 brightness-130 blur-[1px]"
          : "scale-[1.12] opacity-90 brightness-100 blur-[14px]"
          }`}
      />

      {/* Layer 2: Subtle Breathing Glass Specular Sheen */}
      <div
        style={{
          background:
            "linear-gradient(125deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.025) 36%, rgba(9,9,11,0.16) 72%, rgba(255,255,255,0.045) 100%)",
          backgroundSize: "160% 160%",
          animation: "glassSheenDrift 28s ease-in-out infinite alternate",
          boxShadow: hovered
            ? "inset 0 1px 0 0 rgba(255,255,255,0.22), inset 0 -12px 24px -12px rgba(0,0,0,0.65)"
            : "inset 0 1px 0 0 rgba(255,255,255,0.12), inset 0 -12px 24px -12px rgba(0,0,0,0.75)",
        }}
        className={`absolute inset-0 transition-opacity duration-700 ease-out ${hovered ? "opacity-100" : "opacity-80"
          }`}
      />

      {/* Layer 3: Fine Frosted-Glass Micro-Grain */}
      <div
        className={`absolute inset-0 mix-blend-overlay transition-opacity duration-700 ease-out ${hovered ? "opacity-42" : "opacity-34"
          }`}
        style={{
          backgroundImage: `url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='glassGrain'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.88' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23glassGrain)'/%3E%3C/svg%3E")`,
          backgroundSize: "150px 150px",
        }}
      />
    </div>
  );
}

export default function App() {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [headerHovered, setHeaderHovered] = useState(false);
  const [flipped, setFlipped] = useState(false);
  const [delays, setDelays] = useState<number[]>([180, 0, 240, 60, 300, 120]);
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 30);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const handleFlip = () => {
    const steps = [0, 65, 130, 195, 260, 325];
    for (let i = steps.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [steps[i], steps[j]] = [steps[j], steps[i]];
    }
    setDelays(steps);
    setFlipped((prev) => !prev);
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#09090b]">
      {/* Sticky Top Bar (Height-Only Shrink + Hover Glass Focus) */}
      <header
        onMouseEnter={() => setHeaderHovered(true)}
        onMouseLeave={() => setHeaderHovered(false)}
        className={`sticky top-0 z-10 flex items-center justify-center overflow-hidden border-b bg-[#09090b] transition-[height,border-color] duration-500 ease-out ${scrolled ? "h-36" : "h-52"
          } ${headerHovered ? "border-white/20" : "border-white/10"}`}
      >
        <SwirlRenderBackground hovered={headerHovered} />

        {/* Interactive VORTEX / VISION Title (Full Size) */}
        <div
          onClick={handleFlip}
          style={{ fontFamily: "'Cinzel', serif" }}
          className="relative z-10 flex cursor-pointer items-center pl-[0.7em] text-9xl font-bold tracking-[0.7em] uppercase select-none"
        >
          {TOP_WORD.map((char, idx) => {
            const isHovered = hoveredIndex === idx;
            const isOtherHovered = hoveredIndex !== null && !isHovered;
            const duration = 0.46 + (idx % 3) * 0.06;

            return (
              <span
                key={idx}
                onMouseEnter={() => setHoveredIndex(idx)}
                onMouseLeave={() => setHoveredIndex(null)}
                style={{
                  perspective: "900px",
                  animation: isHovered
                    ? `microTremor ${duration}s ease-in-out infinite`
                    : isOtherHovered
                      ? `microSympathy ${duration + 0.16}s ease-in-out infinite`
                      : "none",
                  animationDelay: `-${idx * 130}ms`,
                }}
                className="relative inline-block"
              >
                <span
                  style={{
                    transformStyle: "preserve-3d",
                    transform: flipped ? "rotateX(180deg)" : "rotateX(0deg)",
                    transition: "transform 540ms cubic-bezier(0.22, 1, 0.36, 1)",
                    transitionDelay: `${delays[idx]}ms`,
                  }}
                  className="relative inline-grid place-items-center"
                >
                  {/* Front: VORTEX */}
                  <span
                    style={{ backfaceVisibility: "hidden" }}
                    className="col-start-1 row-start-1 text-zinc-100 drop-shadow-[0_2px_12px_rgba(0,0,0,0.45)]"
                  >
                    {char}
                  </span>

                  {/* Back: VISION */}
                  <span
                    style={{
                      backfaceVisibility: "hidden",
                      transform: "rotateX(180deg)",
                    }}
                    className="col-start-1 row-start-1 text-zinc-100 drop-shadow-[0_2px_12px_rgba(0,0,0,0.45)]"
                  >
                    {UNDER_WORD[idx]}
                  </span>
                </span>
              </span>
            );
          })}
        </div>
      </header>

      {/* Scrollable Main Canvas */}
      <main className="min-h-[180vh] flex-1" />

      {/* Clean Bottom Bar */}
      <footer className="h-10 border-t border-zinc-800/80" />

      <style>{`
        @keyframes microTremor {
          0%   { transform: translate(0px, 0px) rotate(0deg); }
          20%  { transform: translate(-0.55px, 0.35px) rotate(-0.32deg); }
          45%  { transform: translate(0.5px, -0.4px) rotate(0.28deg); }
          70%  { transform: translate(-0.35px, -0.35px) rotate(-0.22deg); }
          90%  { transform: translate(0.45px, 0.25px) rotate(0.25deg); }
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