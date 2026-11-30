const CARDS = [
  {
    title: "Prepare Before",
    body:
      "Make a family emergency plan. Pack water, food, medicines and documents. Know your nearest evacuation point.",
    icon: (
      <>
        <rect x="10" y="26" width="44" height="34" rx="4" fill="#3b2f52" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M22 26v-6a6 6 0 016-6h8a6 6 0 016 6v6" fill="none" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M10 42h44" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M26 50l4 4 8-8" fill="none" stroke="#e4d2fb" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      </>
    ),
  },
  {
    title: "Stay Safe During",
    body:
      "Move to higher ground if advised. Never walk or drive through floodwater. Follow official updates.",
    icon: (
      <>
        <path d="M8 46c6 0 6-5 12-5s6 5 12 5 6-5 12-5 6 5 12 5" fill="none" stroke="#e4d2fb" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M8 56c6 0 6-5 12-5s6 5 12 5 6-5 12-5 6 5 12 5" fill="none" stroke="#8fb4d9" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M32 10c7 8.5 12 14.5 12 20a12 12 0 01-24 0c0-5.5 5-11.5 12-20z" fill="#3b2f52" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M27 32l4 4 7-8" fill="none" stroke="#e4d2fb" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      </>
    ),
  },
  {
    title: "Recover After",
    body:
      "Return home only when authorities say it is safe. Photograph damage for your records. Ask local authorities for support.",
    icon: (
      <>
        <path d="M12 34L32 16l20 18" fill="#2a2f3a" stroke="#e4d2fb" strokeWidth="2.5" strokeLinejoin="round" />
        <rect x="18" y="34" width="28" height="24" fill="#1b1e27" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M28 58V44h8 14" stroke="#e4d2fb" strokeWidth="2.5" fill="none" />
        <circle cx="52" cy="24" r="9" fill="#3b2f52" stroke="#e4d2fb" strokeWidth="2.5" />
        <path d="M52 20v5M52 28v.5" stroke="#e4d2fb" strokeWidth="2.5" strokeLinecap="round" />
      </>
    ),
  },
];

/** Flood Safety: three illustrated cards using inline SVG (no stock photos). */
export default function FloodSafety() {
  return (
    <section id="safety" className="mx-auto mt-16 max-w-[1200px] px-4 sm:px-6">
      <h2 className="text-2xl font-bold text-navy">Flood Safety</h2>
      <p className="mt-1 text-sm text-muted">
        Simple steps for households in Eastern Sri Lanka.
      </p>

      <div className="mt-5 grid gap-4 md:grid-cols-3">
        {CARDS.map((card) => (
          <article key={card.title} className="card p-6 text-center">
            <div
              className="mx-auto mb-4 grid h-24 w-24 place-items-center rounded-2xl bg-panel"
              aria-hidden="true"
            >
              <svg width="64" height="64" viewBox="0 0 64 64" fill="none">
                {card.icon}
              </svg>
            </div>
            <h3 className="text-base font-semibold text-navy">{card.title}</h3>
            <p className="mt-2 text-sm leading-6 text-ink">{card.body}</p>
          </article>
        ))}
      </div>

      <p className="mt-6 text-center text-sm text-ink">
        For official guidance, contact the{" "}
        <span className="font-semibold text-navy">Disaster Management Centre.</span>
      </p>
    </section>
  );
}
