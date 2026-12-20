# Arcane brand guide

Arcane is the name of our Strix Halo inference engine. The visual identity is **arcane sorcery**: deep void-violet backgrounds, mana-cyan highlights, amethyst energy, soft rune geometry, and a serif wordmark that feels like an ancient grimoire crossed with precision hardware. Think a mage's arcane sigil rendered in clean, modern product design — never cartoonish, never neon clutter.

## Logo

| Asset | File | Use |
|---|---|---|
| Sigil mark (SVG) | `docs/brand/arcane-logo.svg` | Site, README, docs, terminal art |
| Sigil mark (PNG, 512px) | `docs/brand/arcane-logo.png` | Raster contexts, avatars |
| Favicon | `docs/brand/favicon.svg` | Web favicon, small marks |
| Static banner (SVG) | `docs/brand/arcane-banner.svg` | Source for the banner |
| Static banner (PNG, 1600×500) | `docs/brand/arcane-banner.png` | README, social preview |
| Animated banner (GIF) | `docs/brand/arcane-banner-animated.gif` | README hero, launches |
| Benchmark chart builder | `docs/brand/make_chart.py` | Regenerate the production chart |
| Banner/animation builders | `docs/brand/make_banner_gif.py`, `docs/brand/make_cli_shots.py` | Rebuild motion and CLI shots |

**Rules**

- Keep clear space around the sigil of at least 25% of its width.
- On dark backgrounds use the gradient mark as-is. Do not recolor it to one flat color unless monochrome printing.
- Do not rotate, squash, outline, or place the wordmark over busy imagery without a dark veil.
- Minimum mark size: 24 px. Minimum wordmark size: 90 px wide.

The sigil is an eight-point arcane star inside a broken rune ring, with a bright mana core and orbiting sparks. The ring stands for the conversation cache (states that persist); the star stands for speculative decoding (many paths verified by one truth); the core stands for the model.

## Palette

| Token | Hex | Usage |
|---|---|---|
| Void | `#050314` | Deepest background |
| Night | `#070418` | Page background |
| Panel | `#100A2B` | Cards, terminals |
| Panel 2 | `#150E39` | Raised cards, hover |
| Line | `#2A1F5E` | Default borders |
| Line bright | `#3A2B78` | Emphasised borders |
| Mana cyan | `#5FE4FF` | Primary accent, links, prompts |
| Sky blue | `#38BDF8` | Data series 1, highlights |
| Amethyst | `#8B6BFF` | Primary brand, buttons, glow |
| Purple | `#A78BFA` | Data series 2, charts |
| Magenta | `#E06BFF` | Gradient end, energy accents |
| Rune gold | `#FFD166` | Warnings only (reserved) |
| Text | `#F3EFFF` | Primary text |
| Muted | `#B3A9D9` | Body copy |
| Dim | `#8A7FB8` | Captions, labels |

**Arcane gradient:** `linear-gradient(100deg, #5FE4FF 0%, #8B6BFF 52%, #E06BFF 100%)`. Use it for wordmark fills, primary buttons, key figures and chart series. Never use the gradient for body text.

## Typography

- **Display / headings:** Cinzel (fallback: Trajan Pro, Georgia, DejaVu Serif). Weight 700–800, generous letter spacing on the wordmark (`.1em`).
- **UI / body:** Inter (fallback: system UI, DejaVu Sans). Weight 400–600.
- **Code / terminal:** JetBrains Mono (fallback: ui-monospace, DejaVu Sans Mono).

Headings are sentence case except the wordmark and eyebrow labels (uppercase, letter-spaced). Body copy stays plain and direct.

## Motion and visual language

- Slow rotating rune rings (18–32 s loops), gentle floating sigil motion (7 s), pulsing core light (2–6 s). Motion is atmospheric, never frantic.
- Sparkles/drifting mana motes in cyan, violet and magenta with soft halos.
- Cards lift `-4px` on hover with an amethyst edge glow. Buttons lift `-2px` with a deeper glow.
- Respect `prefers-reduced-motion`: all decorative animation stops.
- Use the palette consistently for charts: dark background `#0b0620`, old/baseline in muted indigo, new in cyan→purple gradient, light mode background `#faf8ff`.

## Voice

Calm, confident, precise, a little arcane. Short sentences. Numbers speak louder than adjectives. Say **lossless**, **verified**, **measured**, **1M tokens** only when the evidence is in the docs. Avoid exclamation marks and hype words like "revolutionary".

Examples:
- ✅ "Summon the Arcane engine."
- ✅ "Every draft is verified. Output never drifts."
- ✅ "Measured on Radeon 8060S, gfx1151."
- ❌ "The world's most magical AI engine ever!!!!"

## Screenshots and assets

- Product site: `docs/index.html` (self-contained, animated hero, responsive).
- Screenshots: `docs/screenshots/` — generated from the real CLI and the real site with headless Chrome.
- Benchmark charts: `docs/img/*.svg` (dark and light variants for every chart).

## Rebuilding assets

```sh
python3 docs/brand/make_chart.py          # production benchmark chart
python3 docs/brand/make_banner_gif.py     # animated banner GIF
python3 docs/brand/make_cli_shots.py      # CLI screenshots from real output
```
