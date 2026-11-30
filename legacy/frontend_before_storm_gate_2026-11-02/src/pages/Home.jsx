import Hero from "../components/Hero.jsx";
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

/** Redesigned Home: Two-column layout matching reference image. */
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
      {/* Hero section stays full width for impact */}
      <Hero
        config={config}
        location={location}
        setLocation={setLocation}
        scenario={scenario}
        dashboard={dashboard}
      />

      {dashboardError && (
        <div
          role="alert"
          className="mx-auto mt-6 max-w-[1200px] rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800"
        >
          Dashboard error: {dashboardError}
        </div>
      )}

      {/* Main Dashboard Grid */}
      <main className="mx-auto max-w-[1400px] px-4 py-8 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">

          {/* Left Column: Metrics and Map (approx 7/12 width) */}
          <div className="space-y-8 lg:col-span-7">
            <Reveal>
              <StatCards dashboard={dashboard} loading={loading && !dashboard} />
            </Reveal>
            <Reveal delay={100}>
              <CurrentConditions location={location} onApplyScenario={setScenario} />
            </Reveal>
            <Reveal delay={150}>
              <FactorBreakdown riskIndex={dashboard?.risk_index} />
            </Reveal>
            <Reveal delay={200}>
              <HazardMap
                dashboard={dashboard}
                location={location}
                setLocation={setLocation}
              />
            </Reveal>
          </div>

          {/* Right Column: Info and Services (approx 5/12 width) */}
          <div className="space-y-8 lg:col-span-5">
            <Reveal delay={100}>
              <SmartAlert dashboard={dashboard} loading={loading && !dashboard} />
            </Reveal>
            <Reveal delay={200}>
              <Shelters dashboard={dashboard} loading={loading && !dashboard} />
            </Reveal>
            <Reveal delay={300}>
              <FloodSafety />
            </Reveal>
          </div>
        </div>
      </main>

      {/* Prediction panel (moved from /predict) */}
      <Reveal delay={100}>
        <section id="predict" className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
          <PredictPanel config={config} />
        </section>
      </Reveal>

      <CtaBand />
      <Footer config={config} />
    </>
  );
}
