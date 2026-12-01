import { Link } from "react-router-dom";
import { Logo } from "./Navbar.jsx";

const NOTICE =
  "Research prototype built on real satellite flood records (Copernicus GFM, 2015-2026). Not for real emergency decisions.";

/**
 * Dark navy footer. No social icons (the team has supplied no real
 * links) and no invented contact details - placeholders are labelled.
 */
export default function Footer({ config }) {
  return (
    <footer className="bg-navy-deep text-white">
      <div className="mx-auto max-w-[1200px] px-4 py-12 sm:px-6">
        <div className="grid gap-10 md:grid-cols-4">
          {/* Brand */}
          <div>
            <Logo />
            <p className="mt-3 text-sm leading-6 text-white/70">
              FloodGuard is the demo name of a student research project on
              flood hazard detection in Eastern Sri Lanka.
            </p>
            <p className="mt-3 text-[11px] uppercase tracking-wide text-teal">
              ICST University Park, Faculty of Computing
            </p>
          </div>

          {/* Quick Links */}
          <nav aria-label="Footer quick links">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-teal">
              Quick Links
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-white/80">
              <li><a className="hover:text-teal" href="#home">Home</a></li>
              <li><a className="hover:text-teal" href="#hazard-map">Hazard Map</a></li>
              <li><a className="hover:text-teal" href="#predict">Check a place</a></li>
              <li><Link className="hover:text-teal" to="/methodology">Methodology</Link></li>
            </ul>
          </nav>

          {/* Resources */}
          <nav aria-label="Footer resources">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-teal">
              Resources
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-white/80">
              <li><a className="hover:text-teal" href="#safety">Safety Guide</a></li>
              <li><a className="hover:text-teal" href="#shelters">Shelter Finder</a></li>
              <li><Link className="hover:text-teal" to="/methodology#performance">Model Performance</Link></li>
              <li><Link className="hover:text-teal" to="/methodology#references">References</Link></li>
            </ul>
          </nav>

          {/* Contact - placeholders only */}
          <div>
            <h3 className="text-sm font-semibold uppercase tracking-wider text-teal">
              Contact
            </h3>
            <ul className="mt-3 space-y-3 text-sm text-white/80">
              <li>
                <span className="block text-white/60">Project team</span>
                [to be confirmed]
              </li>
              <li>
                <span className="block text-white/60">Emergency hotline</span>
                <span className="inline-block rounded border border-dashed border-white/40 px-2 py-1 text-xs">
                  PLACEHOLDER - verify with the Disaster Management Centre
                  before showing
                </span>
              </li>
            </ul>
          </div>
        </div>

        {/* Project attribution */}
        <div className="mt-10 border-t border-white/15 pt-6">
          <p className="text-xs leading-5 text-white/70">
            <strong className="text-white/90">InnovateNexus</strong> - MA.
            Ammaar (Team Leader), MJM. Milhan, NM. Mubeen, NF. Nifsha, MFH.
            Husna. Supervisor: Ms. Niranjana Puviranjan. ICST University Park,
            Faculty of Computing, HDIT.
          </p>
          <p className="mt-3 text-xs font-semibold text-teal">{NOTICE}</p>
          <p className="mt-1 text-[11px] text-white/50">
            FloodGuard is a demonstration name. Alerts shown are scenario-based
            demos, not official warnings.
          </p>
        </div>
      </div>
    </footer>
  );
}
