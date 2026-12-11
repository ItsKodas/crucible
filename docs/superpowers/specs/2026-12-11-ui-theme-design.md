# UI theme: retro pixel look with colour themes

## Why
The UI works but has no identity. The user wants a retro pixel, CRT-monitor feel, worked out
together in mockups (2026-12-11), and wants to pick the colours from Settings.

## What was decided (in the mockups)
- **Font:** Silkscreen (pixel capitals), replacing macroquad's default font across the UI.
- **Icons:** the 30 two-tone 10x10 pixel icons from the mockup sheet replace the drawn
  vector icons in `icons.rs` (categories, tools, top bar). Main colour plus one accent colour.
- **Shapes:** buttons, panels and boxes get pixel-cut (chamfered) corners. Picked things fill
  with the theme's main colour; hover outlines in it.
- **No scanlines** (tried, dropped).
- **Neon only on what's picked or active**; panels stay dark and quiet so the simulation
  stays the brightest thing on screen.
- **Gauges keep the game's own colours**, not the theme's: the temperature gauge runs cold
  blue to red, orange, yellow, white, like heated materials.

## Colour themes (picked in Settings)
Each is a small set: background, panel, button, main colour, border colour, number colour,
text, dim text, and text-on-main.
- Pink and purple (default)
- Green phosphor
- Amber
- Cold cyan
- Classic (today's blue-grey colours)

The choice is remembered between runs, in `%APPDATA%\Crucible\settings.json` (next to the
creations folder).

## Approaches
- **A. Themes as data (chosen).** `ui.rs`'s colour constants become a `Theme` read through
  one function (`ui::theme()`); every UI colour in `hud.rs`, `app.rs` and `ui.rs` goes
  through it. One place to add a theme. Cost: touching every hard-coded UI colour once.
- **B. Recolour at draw time** (tint everything by one hue). Less work, but can't give each
  theme its own border and number colours, and greys go muddy.
- **C. Separate draw code per theme.** Most freedom, most code to keep in step. Not needed.

## Not part of this
- The simulation's own colours, the world background and crack drawing.
- New UI layout: everything stays where it is today.
- Scanlines or other screen effects.

## Left to the builder
- Exact hex values per theme start from the mockup; the user tunes them by eye.
- How chamfered corners are drawn (small corner cut-outs in macroquad shapes is fine).
- Font sizes: Silkscreen is only crisp at multiples of its pixel size; pick sizes that stay
  crisp.
