/** CTA band: teal-to-blue gradient with a single scroll button. */
export default function CtaBand() {
  return (
    <section
      className="mt-16 w-full"
      style={{
        background: "linear-gradient(90deg, #428DD0 0%, #5DCACF 100%)",
      }}
    >
      <div className="mx-auto max-w-[1200px] px-4 py-12 text-center sm:px-6">
        <h2 className="text-2xl font-bold leading-tight text-white sm:text-3xl">
          Prepared Communities Are Safer Communities.
        </h2>
        <a
          href="#safety"
          className="mt-6 inline-block rounded-full bg-white px-7 py-3 text-sm font-semibold text-navy shadow-lg transition hover:bg-white/90"
        >
          Learn How to Prepare
        </a>
      </div>
    </section>
  );
}
