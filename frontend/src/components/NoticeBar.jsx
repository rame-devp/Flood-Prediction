/** Slim notice pinned above everything. The words come from the server, so every page says the same. */
export default function NoticeBar({ text }) {
  return (
    <div
      role="note"
      aria-label="About this site"
      className="min-h-8 w-full bg-navy-deep px-4 py-1.5 text-center text-[12px] leading-5 text-white/90 sm:text-[13px]"
    >
      {text}
    </div>
  );
}
