import { useState } from "react";
import Hero from "../components/Hero.jsx";
import EarlyWarning from "../components/EarlyWarning.jsx";
import PlaceRecord from "./Predict.jsx";
import FloodStory from "../components/FloodStory.jsx";
import FloodSafety from "../components/FloodSafety.jsx";
import CtaBand from "../components/CtaBand.jsx";
import Footer from "../components/Footer.jsx";
import Reveal from "../components/Reveal.jsx";
import { useVillageForecast } from "../hooks/useVillageForecast.js";

/** Home: the storm opening, the AI early warning, then the evidence and advice behind it. */
export default function Home({ config }) {
  const live = useVillageForecast();
  const [chosen, setChosen] = useState(null);

  function openRecord(gnId) {
    setChosen({ gnId }); // a new object each time, so the same village can be opened again
    document.getElementById("predict").scrollIntoView();
  }

  return (
    <>
      <Hero config={config} live={live} />
      <main>
        <EarlyWarning live={live} onOpenRecord={openRecord} />
        <Reveal>
          <PlaceRecord config={config} chosen={chosen} />
        </Reveal>
        <FloodStory />
        <Reveal>
          <FloodSafety />
        </Reveal>
      </main>
      <CtaBand />
      <Footer notice={config?.notice} />
    </>
  );
}
