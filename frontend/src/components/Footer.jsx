import { Link } from "react-router-dom";
import { Logo } from "./Navbar.jsx";

const LINKS = [
  ["3-day forecast", "/#forecast"],
  ["Check a place", "/#predict"],
  ["January 2024 floods", "/#story"],
  ["Safety guide", "/#safety"],
  ["How it works", "/methodology"],
  ["Test results", "/methodology#early-warning"],
  ["References", "/methodology#references"],
];

export default function Footer({ notice }) {
  return (
    <footer className="bg-navy-deep text-white">
      <div className="mx-auto max-w-[1280px] px-5 py-14 sm:px-8">
        <div className="grid gap-10 md:grid-cols-[1.4fr_1fr_1fr]">
          <div>
            <Logo />
            <p className="mt-3 max-w-sm text-sm leading-6 text-white/75">
              An AI flood early-warning prototype for Eastern Sri Lanka, built on real satellite, rain and river data by
              students of ICST University Park.
            </p>
          </div>

          <nav aria-label="Footer">
            <ul className="space-y-2 text-sm text-white/80">
              {LINKS.map(([label, to]) => (
                <li key={to}>
                  <Link className="hover:text-teal" to={to}>
                    {label}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>

          <div className="text-sm leading-6 text-white/80">
            <p className="font-semibold text-white">In an emergency</p>
            <p className="mt-2">
              <a href="tel:117" className="text-2xl font-bold text-white underline underline-offset-4">
                117
              </a>
            </p>
            <p className="mt-1">Disaster Management Centre, 24 hours</p>
          </div>
        </div>

        <div className="mt-12 border-t border-white/15 pt-6 text-xs leading-5 text-white/70">
          <p>
            <strong className="text-white/90">InnovateNexus</strong>: MA. Ammaar (Team Leader), MJM. Milhan, NM. Mubeen,
            NF. Nifsha, MFH. Husna. Supervisor: Ms. Niranjana Puviranjan. ICST University Park, Faculty of Computing, HDIT.
          </p>
          <p className="mt-3 text-white/90">{notice}</p>
        </div>
      </div>
    </footer>
  );
}
