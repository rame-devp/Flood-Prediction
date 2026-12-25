import { useEffect, useRef, useState } from "react";
import api from "../api";
import { daysAhead, worstDay } from "../forecast.js";

/**
 * Storm gate hero.
 *
 * - Full-screen storm video (public/media/storm.*), a forward-then-reverse
 *   loop so it never visibly jumps.
 * - The title and a light wash flash on each lightning strike. Strike times
 *   come from public/media/storm-lightning.json (measured from the video's
 *   frame brightness).
 * - Scrolling "descends" out of the storm: the video zooms, dims and the copy
 *   lifts away.
 * - Optional thunder audio (browsers only autoplay muted video, so sound is
 *   off until the visitor turns it on).
 * - Visitors who ask for reduced motion get the still poster frame only.
 *
 * The first screen already says what the AI expects. The live panel loads current rainfall
 * and river flow by itself and refreshes every 15 minutes.
 */
export default function Hero({ config, live: forecast }) {
  const sectionRef = useRef(null);
  const stageRef = useRef(null);
  const copyRef = useRef(null);
  const videoRef = useRef(null);
  const flashRef = useRef(null);
  const titleRef = useRef(null);
  const audioRef = useRef(null);
  const [soundOn, setSoundOn] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(false);

  const locations = config?.locations || [];
  const [chosenTown, setLocation] = useState(null);
  const location = chosenTown || config?.default_location || "";
  const worst = worstDay(daysAhead(forecast.data));
  const [live, setLive] = useState({});
  useEffect(() => {
    if (!location) return undefined;
    let current = true;
    const load = () =>
      api
        .currentConditions(location)
        .then((data) => current && setLive({ data }))
        .catch(() => current && setLive({ error: true }));
    setLive({});
    load();
    const timer = setInterval(load, 15 * 60 * 1000);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [location]);
  const now = live.data;
  const readings = [
    ["Rain now", now && `${now.current_rainfall_mm.toFixed(1)} mm`],
    ["Rain, last 7 days", now && `${now.rainfall_7d_mm.toFixed(1)} mm (${now.current_scenario.toLowerCase()} for a week here)`],
    ["Rain, last 30 days", now && `${now.rainfall_30d_mm.toFixed(1)} mm`],
    ["River flow today", now && (now.river_discharge_m3s == null ? "not available" : `${now.river_discharge_m3s.toFixed(1)} m³/s`)],
  ];

  // Respect the visitor's reduced-motion preference, unless they chose to
  // play the storm anyway (remembered in this browser).
  const [systemReduce, setSystemReduce] = useState(false);
  const [motionOptIn, setMotionOptIn] = useState(() => {
    try {
      return localStorage.getItem("floodguard-play-storm") === "1";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setSystemReduce(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  useEffect(() => {
    setReduceMotion(systemReduce && !motionOptIn);
  }, [systemReduce, motionOptIn]);

  function playStorm() {
    setMotionOptIn(true);
    try {
      localStorage.setItem("floodguard-play-storm", "1");
    } catch {
      /* private mode: the choice just isn't remembered */
    }
  }

  // Play or pause the video to match the preference.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (reduceMotion) video.pause();
    else video.play().catch(() => {});
  }, [reduceMotion]);

  // Lightning sync: flash whenever playback crosses a measured strike time.
  useEffect(() => {
    if (reduceMotion) return undefined;
    let strikes = [];
    let frame = 0;
    let last = 0;
    let lastTitleFlash = 0;
    let cancelled = false;

    fetch("/media/storm-lightning.json")
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (!cancelled && data?.strikes) strikes = data.strikes;
      })
      .catch(() => {});

    function fire(strength) {
      const flash = flashRef.current;
      if (flash) {
        flash.style.setProperty("--strike", String(0.35 + 0.55 * strength));
        flash.classList.remove("strike");
        void flash.offsetWidth; // restart the animation
        flash.classList.add("strike");
      }
      const now = performance.now();
      const title = titleRef.current;
      if (title && strength >= 0.4 && now - lastTitleFlash > 900) {
        lastTitleFlash = now;
        title.classList.remove("strike");
        void title.offsetWidth;
        title.classList.add("strike");
      }
    }

    function tick() {
      const video = videoRef.current;
      if (video && !video.paused && strikes.length) {
        const t = video.currentTime;
        const looped = t < last;
        for (const strike of strikes) {
          const crossed = looped ? strike.t > last || strike.t <= t : strike.t > last && strike.t <= t;
          if (crossed) {
            fire(strike.strength);
            break;
          }
        }
        last = t;
      }
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
    };
  }, [reduceMotion]);

  // Scroll descent: zoom and dim the storm as the visitor scrolls past it.
  useEffect(() => {
    if (reduceMotion) return undefined;
    let frame = 0;
    function update() {
      frame = 0;
      const section = sectionRef.current;
      if (!section) return;
      const height = section.offsetHeight || 1;
      const p = Math.min(1, Math.max(0, window.scrollY / height));
      if (stageRef.current) {
        stageRef.current.style.transform = `scale(${1 + 0.18 * p}) translateY(${p * 6}%)`;
        stageRef.current.style.filter = `brightness(${1 - 0.55 * p}) saturate(${1 - 0.3 * p})`;
      }
      if (copyRef.current) {
        copyRef.current.style.opacity = String(Math.max(0, 1 - p * 1.6));
        copyRef.current.style.transform = `translateY(${-p * 60}px)`;
      }
    }
    function onScroll() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      cancelAnimationFrame(frame);
    };
  }, [reduceMotion]);

  function toggleSound() {
    const audio = audioRef.current;
    if (!audio) return;
    if (soundOn) {
      audio.pause();
      setSoundOn(false);
    } else {
      audio.volume = 0.6;
      audio.play().then(() => setSoundOn(true)).catch(() => setSoundOn(false));
    }
  }

  return (
    <section
      id="home"
      ref={sectionRef}
      className="storm-gate -mt-[68px] flex flex-col"
      aria-label="FloodGuard introduction"
    >
      <div ref={stageRef} className="storm-stage" aria-hidden="true">
        {!reduceMotion && (
          <video
            ref={videoRef}
            autoPlay
            muted
            loop
            playsInline
            preload="auto"
            poster="/media/storm-poster.jpg"
          >
            <source src="/media/storm.webm" type="video/webm" />
            <source src="/media/storm.mp4" type="video/mp4" />
          </video>
        )}
      </div>
      <div className="storm-shade" aria-hidden="true" />
      <div className="storm-grain" aria-hidden="true" />
      <div ref={flashRef} className="storm-flash" aria-hidden="true" />
      <audio ref={audioRef} src="/media/thunder.m4a" loop preload="none" />

      <div
        ref={copyRef}
        className="relative mx-auto grid w-full max-w-[1280px] flex-1 items-end gap-10 px-5 pb-28 pt-[150px] sm:px-8 lg:grid-cols-[1.35fr_0.9fr] lg:pb-32"
      >
        {/* Title block */}
        <div className="max-w-3xl">
          <h1
            ref={titleRef}
            className="storm-title font-display animate-fade-up delay-500 mt-5 text-[3.4rem] leading-[0.95] text-white sm:text-[5.2rem] lg:text-[6.6rem]"
          >
            Before the
            <br />
            <em className="text-lilac-bright">water</em> rises.
          </h1>
          <p className="animate-fade-up delay-700 mt-6 max-w-xl text-base leading-7 text-white/80 sm:text-lg">
            FloodGuard is an AI flood early-warning prototype for Ampara, Batticaloa and
            Trincomalee. It reads the rain forecast, river flow and the newest satellite
            picture, then says which villages may flood today and in the next three days.
          </p>
          {worst && (
            <p className="mt-6 text-lg font-semibold text-white sm:text-xl">
              {worst.warned
                ? `${worst.name}: ${worst.warned} villages may flood, ${worst.high} of them at High level.`
                : "No village is expected to flood in the next 3 days."}
            </p>
          )}
          <div className="animate-fade-up delay-1000 mt-9 flex flex-wrap gap-3">
            <a href="#forecast" className="pill-button px-6 py-3 text-sm sm:text-base">
              See the 3-day forecast
            </a>
            <a href="#predict" className="ghost-button px-6 py-3 text-sm sm:text-base">
              Check a place
            </a>
          </div>
        </div>

        {/* Live weather and river readings from Open-Meteo */}
        <div className="glass-card animate-fade-up delay-1000 self-end p-6 text-white sm:p-7">
          <div className="flex items-start justify-between gap-3">
            <h2 className="eyebrow !text-white/70">Live conditions</h2>
            <span className="rounded-full border border-white/15 bg-white/5 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.18em] text-white/70">
              Open-Meteo
            </span>
          </div>

          <label className="mt-5 block text-xs font-medium text-white/70">
            Location
            <select
              value={location}
              onChange={(event) => setLocation(event.target.value)}
              className="field mt-1.5 w-full rounded-xl px-3 py-2.5 text-sm font-semibold"
            >
              {locations.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>

          <dl className="mt-6 space-y-3 text-sm" aria-live="polite">
            {readings.map(([label, value]) => (
              <div key={label} className="flex items-center justify-between gap-3 border-t border-white/10 pt-3">
                <dt className="text-white/60">{label}</dt>
                <dd className="font-semibold">{value || (live.error ? "unavailable" : "loading…")}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-5 border-t border-white/10 pt-3 text-[11px] italic leading-4 text-white/55">
            {live.error
              ? "Could not reach Open-Meteo. Check the internet connection."
              : `${now ? `Updated ${now.observation_time_local.replace("T", " ")} (Sri Lanka). ` : ""}Weather-model estimates, not gauge readings.`}
          </p>
        </div>
      </div>

      {/* Bottom bar: sound, scroll cue, footage credit */}
      <div className="absolute inset-x-0 bottom-0 z-10 mx-auto flex max-w-[1280px] items-end justify-between px-5 pb-6 text-[11px] text-white/60 sm:px-8">
        <button
          type="button"
          onClick={toggleSound}
          aria-pressed={soundOn}
          className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-black/20 px-3.5 py-1.5 whitespace-nowrap font-medium tracking-wide text-white/80 backdrop-blur transition hover:bg-white/10"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <path d="M11 5 6 9H2v6h4l5 4V5z" />
            {soundOn ? <path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14" /> : <path d="M22 9l-6 6M16 9l6 6" />}
          </svg>
          {soundOn ? "Sound on" : "Sound off"}
        </button>
        {/* Reduced motion is on: offer the storm instead of forcing it */}
        {reduceMotion && (
          <button
            type="button"
            onClick={playStorm}
            className="ml-2 mr-auto inline-flex items-center gap-2 rounded-full border border-white/20 bg-black/20 px-3.5 py-1.5 whitespace-nowrap font-medium tracking-wide text-white/80 backdrop-blur transition hover:bg-white/10"
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M7 4.5v15l13-7.5z" />
            </svg>
            Play storm
          </button>
        )}
        <a href="#forecast" className="scroll-cue hidden flex-col items-center gap-2 uppercase tracking-[0.3em] sm:flex" aria-label="Scroll to the forecast">
          Descend
          <span aria-hidden="true" />
        </a>
        <p className="max-w-[12rem] text-right leading-4">The storm video is an illustration</p>
      </div>
    </section>
  );
}
