import { useEffect, useState } from "react";
import Hero from "../components/Hero.jsx";
import RainWatch from "../components/RainWatch.jsx";
import EarlyWarning from "../components/EarlyWarning.jsx";
import RainRiver from "../components/RainRiver.jsx";
import PlaceRecord from "./Predict.jsx";
import FloodSafety from "../components/FloodSafety.jsx";
import CtaBand from "../components/CtaBand.jsx";
import Footer from "../components/Footer.jsx";
import Reveal from "../components/Reveal.jsx";
import { useLive } from "../hooks/useLive.js";

/** Home: the storm opening, the rain and alerts, the AI early warning, then the weather, record and advice behind it. */
export default function Home({ config }) {
  const live = useLive();
  const [chosen, setChosen] = useState(null);
  const loaded = Boolean(live.data);

  // the sections grow when the forecast arrives, so a link to one of them has to land again
  useEffect(() => {
    if (loaded) document.getElementById(window.location.hash.slice(1))?.scrollIntoView({ behavior: "instant" });
  }, [loaded]);

  function openRecord(gnId) {
    setChosen({ gnId }); // a new object each time, so the same village can be opened again
    document.getElementById("predict").scrollIntoView();
  }

  return (
    <>
      <Hero config={config} live={live} />
      <main>
        <RainWatch live={live} />
        <EarlyWarning live={live} onOpenRecord={openRecord} />
        <RainRiver live={live} />
        <Reveal>
          <PlaceRecord chosen={chosen} />
        </Reveal>
        <Reveal>
          <FloodSafety />
        </Reveal>
      </main>
      <CtaBand />
      <Footer notice={config?.notice} />
    </>
  );
}
