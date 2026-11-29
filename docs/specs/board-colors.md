---
title: Board Colors
description: Design constraints for the shared board's palette, signals, gems and 3D rendering.
date: 2026-11-15
status: active
tags: [specs, ui, web]
---

# Board colors

## Scope

The shared board and browser [3D table](web.md#table) use
[palette.css](../../ui/static/palette.css). The browser's `colors.html` is a normative design
guideline alongside this specification: it defines the palette's visual examples, token roles,
gem cuts, and the action surfaces (card menu, draft confirmation) in each signal state. Keep the
catalog, this specification, and the palette consistent when changing colors or their roles.

## Palette

Use palette tokens for colors throughout CSS, canvases and 3D materials; do not introduce
literal colors at use sites. Canvas and 3D code read the computed tokens via
[palette.ts](../../web/src/table/palette.ts).

## Signals

Apply the catalog's signal meanings consistently to the 2D board and 3D halos and labels.
`ok` also marks chips coming in; `danger` marks chips leaving. Signal grounds provide
backgrounds for banners, pills and toasts.

## Gems

- Never rely on hue alone. The gem glyph follows its 3D cut; the catalog shows the mapping.
  The 3D table's chips and every printed face (card bonuses and costs, noble requirements,
  card backs) carry the cut or glyph. The 2D board's pips and tokens carry their count.
- Gems keep the game's color order everywhere: white, blue, green, red, black, then gold.

## Floors

- Text pairs the board prints, including a gem's ink on its chip and paper ink on every card
  tint, reach WCAG AA, 4.5 : 1.
- Gem chips stay at least 0.10 apart in OKLab under typical vision and under simulated
  deuteranopia, protanopia and tritanopia (Machado et al. 2009, full severity); the glyphs
  separate what remains closer.
- The browser E2E checks both floors against the live tokens independently of the catalog display.

## 3D

- Materials, lights (`light-key`, `light-fill`), felt and printed faces take their colors from
  tokens. The table renders with Khronos PBR Neutral tone mapping so tokens keep their hue
  under light.
- Halos use signal tokens unlit (no tone mapping), so a signal reads the same on any piece.
