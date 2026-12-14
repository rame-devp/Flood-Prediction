const DEFAULT_TEXT =
  "Research prototype built on real satellite flood records (Copernicus GFM, 2015-2026). Not for real emergency decisions.";

/** Slim persistent notice bar pinned above everything. */
export default function NoticeBar({ text }) {
  return (
    <div
      role="note"
      aria-label="Research prototype notice"
      className="w-full bg-navy-deep px-4 py-1.5 text-center text-[12px] leading-5 tracking-wide text-white/90 sm:text-[13px]"
    >
      {text || DEFAULT_TEXT}
    </div>
  );
}
