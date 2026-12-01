import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";

const LINKS = [
  { label: "Home", href: "#home" },
  { label: "Flood story", href: "#story" },
  { label: "Hazard Map", href: "#hazard-map" },
  { label: "Alerts", href: "#alerts" },
  { label: "Shelters", href: "#shelters" },
  { label: "Safety Guide", href: "#safety" },
];

/** Droplet logo + wordmark. */
export function Logo({ dark = false }) {
  return (
    <span className="inline-flex items-center gap-2">
      <svg
        width="26"
        height="26"
        viewBox="0 0 24 24"
        aria-hidden="true"
        focusable="false"
      >
        <path
          d="M12 2.5c3.6 4.4 6.5 7.7 6.5 11.2A6.5 6.5 0 0 1 12 20.2a6.5 6.5 0 0 1-6.5-6.5C5.5 10.2 8.4 6.9 12 2.5z"
          fill="#c9a7e8"
        />
        <path
          d="M9.4 13.8a2.6 2.6 0 0 0 2.6 2.6"
          fill="none"
          stroke="#0a0b10"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
      </svg>
      <span
        className={`text-lg font-bold tracking-tight ${
          dark ? "text-navy" : "text-white"
        }`}
      >
        FloodGuard
      </span>
    </span>
  );
}

/**
 * Glass navbar with anchor links and the teal "Check a place" pill
 * (the mockup's Login button - this system has no accounts).
 */
export default function Navbar() {
  const [open, setOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const location = useLocation();
  const menuRef = useRef(null);
  const onHome = location.pathname === "/";

  // Close the mobile menu when clicking outside or pressing Escape.
  useEffect(() => {
    function onKey(event) {
      if (event.key === "Escape") setOpen(false);
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  // Transparent over the storm hero, dark glass once the page scrolls.
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  const solid = scrolled || !onHome || open;

  function hrefFor(href) {
    // On sub-pages, anchors need to return to the home page first.
    return onHome ? href : `/${href}`;
  }

  return (
    <header className="sticky top-0 z-50 px-3 pt-3 sm:px-6">
      <nav
        aria-label="Main navigation"
        className={`mx-auto flex h-14 max-w-[1280px] items-center justify-between rounded-2xl border px-4 transition-all duration-500 sm:px-6 ${solid ? "glass border-white/10" : "border-transparent bg-transparent"}`}
      >
        <a href="#home" className="rounded-lg" aria-label="FloodGuard home">
          <Logo dark />
        </a>

        {/* Desktop links */}
        <ul className="hidden items-center gap-6 md:flex">
          {LINKS.map((link) => (
            <li key={link.label}>
              <a
                href={hrefFor(link.href)}
                className="rounded-md px-1 py-1 text-sm font-medium text-white/80 transition hover:text-lilac"
              >
                {link.label}
              </a>
            </li>
          ))}
          <li>
            <a
              href="#predict"
              className="pill-button inline-block px-5 py-2 text-sm"
            >
              Check a place
            </a>
          </li>
        </ul>

        {/* Mobile hamburger */}
        <button
          type="button"
          className="rounded-md p-2 text-white md:hidden"
          aria-expanded={open}
          aria-controls="mobile-menu"
          aria-label={open ? "Close menu" : "Open menu"}
          onClick={() => setOpen((value) => !value)}
        >
          <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
            {open ? (
              <path
                d="M6 6l12 12M18 6L6 18"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            ) : (
              <path
                d="M4 7h16M4 12h16M4 17h16"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            )}
          </svg>
        </button>
      </nav>

      {/* Mobile menu */}
      {open && (
        <div
          id="mobile-menu"
          ref={menuRef}
          className="glass mx-auto mt-2 max-w-[1280px] p-3 md:hidden"
        >
          <ul className="flex flex-col gap-1">
            {LINKS.map((link) => (
              <li key={link.label}>
                <a
                  href={hrefFor(link.href)}
                  onClick={() => setOpen(false)}
                  className="block rounded-lg px-3 py-2.5 text-sm font-medium text-white/85 hover:bg-white/10"
                >
                  {link.label}
                </a>
              </li>
            ))}
            <li>
              <a
                href="#predict"
                onClick={() => setOpen(false)}
                className="pill-button mt-1 block px-3 py-2.5 text-center text-sm"
              >
                Check a place
              </a>
            </li>
          </ul>
        </div>
      )}
    </header>
  );
}
