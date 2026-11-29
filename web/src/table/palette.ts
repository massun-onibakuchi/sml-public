// The table's colors, read from the board's palette (ui/static/palette.css) so the 2D board,
// the 3D table and the color catalog share one source.

import { Color as ThreeColor } from "three";
import { COLORS, type Color } from "./model.ts";

export interface GemPalette {
  base: ThreeColor;
  hi: ThreeColor;
  lo: ThreeColor;
  ink: ThreeColor;
  tint: ThreeColor;
  // CSS forms, for canvas drawing.
  css: { base: string; hi: string; lo: string; ink: string; tint: string };
}

export interface Palette {
  css(token: string): string;
  color(token: string): ThreeColor;
  gem: Record<Color, GemPalette>;
}

export function readPalette(root: Element = document.documentElement): Palette {
  const style = getComputedStyle(root);
  const css = (token: string): string => {
    const value = style.getPropertyValue(`--${token}`).trim();
    if (!value) throw new Error(`the palette has no --${token}`);
    return value;
  };
  const color = (token: string): ThreeColor => new ThreeColor().setStyle(css(token));
  const gem = Object.fromEntries(COLORS.map((name) => {
    const forms = {
      base: css(`gem-${name}`), hi: css(`gem-${name}-hi`), lo: css(`gem-${name}-lo`), ink: css(`gem-${name}-ink`),
      // Gold has no card face; its tint is its highlight.
      tint: name === "gold" ? css("gem-gold-hi") : css(`gem-${name}-tint`),
    };
    const three = (value: string) => new ThreeColor().setStyle(value);
    return [name, {
      base: three(forms.base), hi: three(forms.hi), lo: three(forms.lo), ink: three(forms.ink), tint: three(forms.tint), css: forms,
    }];
  })) as Record<Color, GemPalette>;
  return { css, color, gem };
}
