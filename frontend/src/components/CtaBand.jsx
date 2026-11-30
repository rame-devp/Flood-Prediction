/** Closing band: one line of copy and a single scroll button, storm style. */
export default function CtaBand() {
  return (
    <section className="relative mt-24 w-full overflow-hidden border-y border-white/10">
      <div
        aria-hidden="true"
        className="absolute inset-0 bg-[url('/media/storm-poster.jpg')] bg-cover bg-[center_75%] opacity-35"
      />
      <div aria-hidden="true" className="absolute inset-0 bg-gradient-to-b from-storm via-storm/40 to-storm" />
      <div className="relative mx-auto max-w-[1200px] px-5 py-24 text-center sm:px-8">
        <p className="eyebrow">Prepared communities are safer communities</p>
        <h2 className="font-display mx-auto mt-5 max-w-3xl text-[2.6rem] leading-[1.05] text-white sm:text-[3.6rem]">
          The storm is the warning. Preparation is the answer.
        </h2>
        <a href="#safety" className="pill-button mt-9 inline-block px-7 py-3 text-sm">
          Learn how to prepare
        </a>
      </div>
    </section>
  );
}
