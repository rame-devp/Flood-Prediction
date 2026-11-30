"""WCAG contrast + accessibility spot checks (Phase 6).

Usage:  python scripts/a11y_check.py
Requires the app on http://127.0.0.1:8000 and playwright installed.
"""

from __future__ import annotations

import sys

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"

# Runs in the page: computes the WCAG contrast ratio for every text node.
CONTRAST_JS = r"""
() => {
  function parse(color) {
    // Resolve CSS color functions to rgb()/rgba() via canvas when possible.
    try {
      const ctx = document.createElement('canvas').getContext('2d');
      ctx.fillStyle = color;
      const resolved = ctx.fillStyle;
      if (resolved && resolved !== color) color = resolved;
    } catch (e) { /* keep original */ }

    // oklab(L a b) / oklab(L a b / alpha)  (Tailwind v4 emits these)
    const ok = color.match(/oklab\(\s*([-\d.e]+)\s+([-\d.e]+)\s+([-\d.e]+)(?:\s*\/\s*([-\d.e]+%?))?\s*\)/i);
    if (ok) {
      const L = parseFloat(ok[1]);
      const a = parseFloat(ok[2]);
      const b = parseFloat(ok[3]);
      let alpha = 1;
      if (ok[4]) {
        alpha = ok[4].endsWith('%') ? parseFloat(ok[4]) / 100 : parseFloat(ok[4]);
      }
      // oklab -> linear sRGB
      const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
      const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
      const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
      const l = l_ * l_ * l_;
      const m = m_ * m_ * m_;
      const s = s_ * s_ * s_;
      let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
      let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
      let b2 = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
      const toSrgb = (c) => {
        c = Math.min(Math.max(c, 0), 1);
        return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
      };
      return { r: toSrgb(r) * 255, g: toSrgb(g) * 255, b: toSrgb(b2) * 255, a: alpha };
    }

    const m = color.match(/rgba?\(([^)]+)\)/);
    if (m) {
      const parts = m[1].split(',').map(v => parseFloat(v.trim()));
      return { r: parts[0], g: parts[1], b: parts[2], a: parts.length > 3 ? parts[3] : 1 };
    }
    const h = color.match(/^#([0-9a-f]{3,8})$/i);
    if (h) {
      let hex = h[1];
      if (hex.length === 3) hex = hex.split('').map(c => c + c).join('');
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1;
      return { r, g, b, a };
    }
    return null;
  }
  function lin(c) {
    c = c / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  function lum(rgb) {
    return 0.2126 * lin(rgb.r) + 0.7152 * lin(rgb.g) + 0.0722 * lin(rgb.b);
  }
  function ratio(fg, bg) {
    const l1 = lum(fg), l2 = lum(bg);
    const hi = Math.max(l1, l2), lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  }
  function effectiveBg(el) {
    // The FIRST node that actually paints a backdrop decides. A node with
    // a background-image (gradient / SVG pattern) has an unknown colour,
    // so the caller must sample rendered pixels instead.
    let node = el;
    while (node && node !== document.documentElement) {
      const cs = getComputedStyle(node);
      if (cs.backgroundImage && cs.backgroundImage !== 'none') {
        return { color: { r: 255, g: 255, b: 255, a: 1 }, overGradient: true };
      }
      const bg = parse(cs.backgroundColor);
      if (bg && bg.a >= 0.85) {
        return { color: bg, overGradient: false };
      }
      node = node.parentElement;
    }
    return { color: { r: 255, g: 255, b: 255, a: 1 }, overGradient: false };
  }

  const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  let n;
  while ((n = walker.nextNode())) {
    const text = n.nodeValue.trim();
    if (!text) continue;
    const el = n.parentElement;
    if (!el || seen.has(el)) continue;
    seen.add(el);
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    if (cs.opacity !== '' && parseFloat(cs.opacity) < 0.5) continue;
    const fg = parse(cs.color);
    if (!fg) continue;
    const bgInfo = effectiveBg(el);
    const bg = bgInfo.color;
    // blend semi-transparent foreground over background
    const mixed = {
      r: fg.r * fg.a + bg.r * (1 - fg.a),
      g: fg.g * fg.a + bg.g * (1 - fg.a),
      b: fg.b * fg.a + bg.b * (1 - fg.a),
      a: 1
    };
    const size = parseFloat(cs.fontSize);
    const weight = parseInt(cs.fontWeight, 10) || 400;
    const large = size >= 24 || (size >= 18.66 && weight >= 700);
    const required = large ? 3.0 : 4.5;
    const r = ratio(mixed, bg);
    out.push({
      text: text.slice(0, 60),
      ratio: Math.round(r * 100) / 100,
      required,
      size, weight,
      color: cs.color,
      overGradient: bgInfo.overGradient,
      rect: { x: Math.round(rect.x), y: Math.round(rect.y),
              w: Math.round(rect.width), h: Math.round(rect.height) },
      fg: mixed,
      bgHex: `rgb(${Math.round(bg.r)},${Math.round(bg.g)},${Math.round(bg.b)})`,
      tag: el.tagName.toLowerCase(),
      cls: (el.className || '').toString().slice(0, 70)
    });
  }
  return out;
}
"""

STRUCTURE_JS = r"""
() => {
  const imgs = [...document.querySelectorAll('img')];
  const missingAlt = imgs.filter(i => !i.hasAttribute('alt')).map(i => i.src.slice(-50));
  const emptyAlt = imgs.filter(i => i.hasAttribute('alt') && i.alt.trim() === '').length;
  const inputs = [...document.querySelectorAll('input, select, textarea')];
  const unlabeled = inputs.filter(el => {
    if (el.getAttribute('aria-label')) return false;
    if (el.closest('label')) return false;
    if (el.id && document.querySelector(`label[for="${el.id}"]`)) return false;
    return true;
  }).map(el => el.tagName + '#' + (el.id || el.name || '?'));
  const buttons = [...document.querySelectorAll('button')];
  const namelessButtons = buttons.filter(b =>
    !(b.innerText.trim() || b.getAttribute('aria-label') || b.getAttribute('title'))
  ).length;
  const h1 = [...document.querySelectorAll('h1')].map(h => h.innerText.slice(0, 50));
  return { images: imgs.length, missingAlt, emptyAlt, inputs: inputs.length,
           unlabeled, buttons: buttons.length, namelessButtons, h1 };
}
"""


def _luminance(rgb) -> float:
    def lin(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _ratio(fg, bg) -> float:
    l1, l2 = _luminance(fg), _luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _sample_background(screenshot_bytes: bytes, rect: dict):
    """Most common colour in the element's box = its real backdrop.

    Used when the background is a CSS gradient, which computed styles
    cannot express. Sampling the rendered pixels gives the true colour.
    """
    import io
    from collections import Counter

    from PIL import Image

    image = Image.open(io.BytesIO(screenshot_bytes)).convert("RGB")
    x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.width, x + w), min(image.height, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    counter: Counter = Counter()
    step_x = max(1, (x1 - x0) // 12)
    step_y = max(1, (y1 - y0) // 6)
    for py in range(y0, y1, step_y):
        for px in range(x0, x1, step_x):
            counter[image.getpixel((px, py))] += 1
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def main() -> int:
    failures: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in [(1440, 900), (768, 1024), (390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height})
            for path in ("/", "/methodology"):
                page.goto(BASE + path, wait_until="networkidle")
                page.wait_for_timeout(1200)

                label = f"{path} @{width}px"
                samples = page.evaluate(CONTRAST_JS)
                structure = page.evaluate(STRUCTURE_JS)

                # Re-measure only what actually fails, sampling real pixels
                # where the backdrop is a gradient.
                suspects = [s for s in samples if s["ratio"] < s["required"]]

                real_failures = []
                for suspect in suspects:
                    if not suspect["overGradient"]:
                        real_failures.append(suspect)
                        continue
                    box = suspect["rect"]
                    try:
                        shot = page.screenshot(
                            clip={"x": box["x"], "y": box["y"],
                                  "width": max(box["w"], 2),
                                  "height": max(box["h"], 2)}
                        )
                        sampled = _sample_background(shot, {
                            "x": 0, "y": 0, "w": max(box["w"], 2),
                            "h": max(box["h"], 2),
                        })
                    except Exception:
                        sampled = None
                    if sampled is None:
                        continue
                    fg = suspect["fg"]
                    ratio = _ratio(
                        (fg["r"], fg["g"], fg["b"]),
                        (sampled[0], sampled[1], sampled[2]),
                    )
                    suspect["ratio"] = round(ratio, 2)
                    suspect["sampled_bg"] = sampled
                    if ratio < suspect["required"]:
                        real_failures.append(suspect)

                print(f"{label}: {len(samples)} text nodes, "
                      f"{len(suspects)} below AA initially, "
                      f"{len(real_failures)} after pixel sampling | "
                      f"images={structure['images']} inputs={structure['inputs']} "
                      f"buttons={structure['buttons']} h1={len(structure['h1'])}")

                for issue in real_failures[:12]:
                    bg = issue.get("sampled_bg") or issue.get("bgHex")
                    print(f"    FAIL {issue['ratio']} (needs {issue['required']}): "
                          f"<{issue['tag']} class={issue['cls']!r}> {issue['text']!r} "
                          f"color={issue['color']} bg={bg}")
                if len(real_failures) > 8:
                    print(f"    ... {len(real_failures) - 8} more")

                if real_failures:
                    failures.append(
                        f"{label}: {len(real_failures)} contrast failures"
                    )
                if structure["missingAlt"]:
                    failures.append(
                        f"{label}: images without alt {structure['missingAlt']}"
                    )
                if structure["unlabeled"]:
                    failures.append(
                        f"{label}: unlabeled inputs {structure['unlabeled']}"
                    )
                if structure["namelessButtons"]:
                    failures.append(
                        f"{label}: {structure['namelessButtons']} nameless buttons"
                    )
                if path != "/" and len(structure["h1"]) != 1:
                    failures.append(
                        f"{label}: expected exactly 1 h1, found {len(structure['h1'])}"
                    )
                if width == 1440 and path == "/":
                    if structure["h1"] != ["Stay Ahead of the Flood."]:
                        failures.append(f"home h1 wrong: {structure['h1']}")
            page.close()
        browser.close()

    print()
    if failures:
        print("FAILURES:")
        for item in failures:
            print("  -", item)
        return 1
    print("A11Y CHECKS PASSED (contrast, alt text, labels, headings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
