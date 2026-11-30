import Hero from "../components/Hero.jsx";
import FloodStory from "../components/FloodStory.jsx";
import StatCards from "../components/StatCards.jsx";
import FactorBreakdown from "../components/FactorBreakdown.jsx";
import CurrentConditions from "../components/CurrentConditions.jsx";
import HazardMap from "../components/HazardMap.jsx";
import PredictPanel from "../pages/Predict.jsx";
import SmartAlert from "../components/SmartAlert.jsx";
import Shelters from "../components/Shelters.jsx";
import FloodSafety from "../components/FloodSafety.jsx";
import CtaBand from "../components/CtaBand.jsx";
import Footer from "../components/Footer.jsx";
import Reveal from "../components/Reveal.jsx";

function ChapterHeading({ id, chapter, title, children }) {
  return (
    <div id={id} className="mx-auto max-w-[1280px] px-5 pt-28 sm:px-8">
      <p className="eyebrow">{chapter}</p>
      <h2 className="font-display mt-4 max-w-3xl text-[2.4rem] leading-[1.05] text-navy sm:text-[3.4rem]">{title}</h2>
      {children && <p className="mt-5 max-w-2xl text-base leading-7 text-ink/80">{children}</p>}
    </div>
  );
}

/** Storm gate home: cinematic opening, the real flood story, then the live dashboard. */
export default function Home({
  config,
  location,
  setLocation,
  scenario,
  setScenario,
  dashboard,
  dashboardError,
  loading,
}) {
  return (
    <>
      <Hero
        config={config}
        location={location}
        setLocation={setLocation}
        scenario={scenario}
        dashboard={dashboard}
      />

      <FloodStory />

      <ChapterHeading id="dashboard" chapter="Chapter two · The live dashboard" title={`Conditions in ${location}`}>
        Today's rainfall from Open-Meteo, the team's scenario risk index, and
        the six monitored towns. Change the town in the risk panel at the top.
      </ChapterHeading>

      {dashboardError && (
        <div role="alert" className="mx-auto mt-6 max-w-[1200px] rounded-xl border border-danger/40 bg-danger-soft px-4 py-3 text-sm text-danger">
          Dashboard error: {dashboardError}
        </div>
      )}

      <main className="mx-auto max-w-[1280px] space-y-10 px-5 py-10 sm:px-8">
        <Reveal>
          <StatCards dashboard={dashboard} loading={loading && !dashboard} />
        </Reveal>
        <div className="grid gap-10 lg:grid-cols-2">
          <Reveal delay={100}>
            <CurrentConditions location={location} onApplyScenario={setScenario} />
          </Reveal>
          <Reveal delay={150}>
            <FactorBreakdown riskIndex={dashboard?.risk_index} />
          </Reveal>
        </div>
      </main>

      <Reveal>
        <HazardMap dashboard={dashboard} location={location} setLocation={setLocation} />
      </Reveal>
      <Reveal>
        <SmartAlert dashboard={dashboard} loading={loading && !dashboard} />
      </Reveal>
      <Reveal>
        <Shelters dashboard={dashboard} loading={loading && !dashboard} />
      </Reveal>
      <Reveal>
        <FloodSafety />
      </Reveal>

      <Reveal delay={100}>
        <section id="predict" className="mx-auto max-w-[1280px] px-5 pb-10 pt-24 sm:px-8">
          <PredictPanel config={config} />
        </section>
      </Reveal>

      <CtaBand />
      <Footer config={config} />
    </>
  );
}
