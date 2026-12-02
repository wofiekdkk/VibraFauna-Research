import Link from "next/link";

export default function Home() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-vf-bg">
      {/* ambient background glow */}
      <div className="pointer-events-none absolute inset-0">
        <div className="absolute left-1/2 top-1/3 h-[600px] w-[600px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-vf-green/10 blur-[160px]" />
        <div className="absolute inset-0 vf-scanline" />
      </div>

      {/* top nav */}
      <header className="relative z-10 flex items-center justify-between px-8 py-6 md:px-16">
        <span className="font-grotesk text-lg tracking-widest text-white">
          VIBRA<span className="text-vf-green">FAUNA</span>
        </span>
        <div className="flex items-center gap-2 text-xs text-vf-textdim">
          <span className="h-2 w-2 rounded-full bg-vf-green shadow-glow" />
          SYSTEM OPERATIONAL
        </div>
      </header>

      {/* hero */}
      <section className="relative z-10 flex flex-col items-center px-6 pt-24 text-center md:pt-32">
        <span className="mb-6 rounded-full border border-vf-border px-4 py-1 text-xs tracking-widest text-vf-textdim">
          MULTIMODAL AIOT FARM PLATFORM
        </span>

        <h1 className="font-grotesk text-5xl font-medium leading-tight tracking-tight text-white md:text-7xl">
          Vibra<span className="text-vf-green">Fauna</span>
        </h1>

        <p className="mt-8 max-w-2xl font-grotesk text-2xl leading-snug text-white/90 md:text-4xl">
          UNDERSTAND THE FARM
          <br />
          BEFORE THE FARM SEES THE THREAT.
        </p>

        <p className="mt-6 max-w-xl text-sm text-vf-textdim md:text-base">
          Multimodal ground vibration + computer vision for intelligent farm
          monitoring. A live, cinematic digital twin of your land, your herd,
          and everything approaching it.
        </p>

        <div className="mt-12 flex flex-col gap-4 sm:flex-row">
          <Link
            href="/live"
            className="rounded-md bg-vf-green px-8 py-3 text-sm font-semibold tracking-wide text-black shadow-glow transition hover:brightness-110"
          >
            OPEN LIVE FARM
          </Link>
          <Link
            href="/live?mode=twin"
            className="rounded-md border border-vf-border px-8 py-3 text-sm font-semibold tracking-wide text-white/90 transition hover:border-vf-green/60 hover:text-vf-green"
          >
            EXPLORE DIGITAL TWIN
          </Link>
        </div>
      </section>

      {/* footer strip */}
      <div className="absolute bottom-0 left-0 right-0 z-10 flex justify-center gap-10 border-t border-vf-border py-5 text-[11px] tracking-widest text-vf-textdim">
        <span>SEISMIC NETWORK</span>
        <span>MULTIMODAL FUSION</span>
        <span>WILDLIFE INTRUSION AI</span>
        <span>DIGITAL TWIN</span>
      </div>
    </main>
  );
}
