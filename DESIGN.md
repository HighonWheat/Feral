# Feral Design System (`DESIGN.md`)

## Visual Thesis
Calm, high-craft dark desktop studio inspired by Raycast AI, Linear, and Project Odysseus: 95% monochrome carbon-zinc tonal elevation, `1px` hairline `rgba` borders, generous negative space, strict sentence-case typography, and a single warm ember accent (`#FF6B3D`) reserved for primary actions.

## Anti-Slop Rules
- Never use background graph-paper grids, decorative blobs, or neon cyan/purple gradients.
- Never use `border-left: 3px solid <accent>` on cards.
- Never use shouting `ALL-CAPS` navigation tabs or `//` tactical prefixes.
- Never show 3 permanent side-by-side columns: pair a slim `220px` navigation rail with a spacious centered stage (`max-width: 760px` in Chat, `1080px` in dashboards) and keep the Context Panel collapsed as a slide-over drawer until invoked.
- Tuck secondary creation forms (new agent, new DAG node, text snippet ingest, new collection) inside clean disclosures or popovers so primary views stay quiet.

## Typography
- **UI & Display:** `Plus Jakarta Sans` (`400`, `500`, `600`, `700`), sentence case, `-0.02em` heading tracking.
- **Code & Metrics:** `JetBrains Mono` (`400`, `500`) with `font-variant-numeric: tabular-nums`.

## Color Tokens
- `--bg-rail`: `#0B0C0E`
- `--bg-canvas`: `#101114`
- `--bg-surface`: `#16181D`
- `--bg-elevated`: `#1C1F26`
- `--border-subtle`: `rgba(255, 255, 255, 0.07)`
- `--border-strong`: `rgba(255, 255, 255, 0.13)`
- `--text-primary`: `#F3F4F6`
- `--text-secondary`: `#9CA3AF`
- `--text-muted`: `#6B7280`
- `--accent`: `#FF6B3D`
