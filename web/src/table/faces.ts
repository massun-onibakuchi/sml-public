// Printed faces, drawn on canvases from the palette: card fronts and backs, noble tiles and
// the felt. Every gem appears with its glyph as well as its hue, matching its 3D cut, so a
// color never carries meaning alone.

import { CanvasTexture, LinearMipmapLinearFilter, SRGBColorSpace, type Texture } from "three";
import { BONUS_COLORS, type Card, type Color, type Noble } from "./model.ts";
import type { Palette } from "./palette.ts";

// Card faces at 1 : 1.4, drawn large enough for a close card on a high-density screen.
export const CARD_PX = { width: 360, height: 504 };
const NOBLE_PX = 360;
const SERIF = "Georgia, 'Times New Roman', serif";
const SANS = "system-ui, -apple-system, 'Segoe UI', sans-serif";

type Context = CanvasRenderingContext2D;

// A gem's glyph in a unit box centred on the origin, as a path to fill or stroke: the outline
// of its cut (round brilliant, pear, emerald, trillion, hexagon, star).
export function glyphPath(ctx: Context | Path2D, color: Color, size: number): void {
  const r = size / 2;
  const polygon = (corners: [number, number][]) => {
    ctx.moveTo(corners[0][0] * r, corners[0][1] * r);
    for (const [x, y] of corners.slice(1)) ctx.lineTo(x * r, y * r);
    ctx.closePath();
  };
  switch (color) {
    case "white":
      ctx.moveTo(r * 0.92, 0);
      ctx.arc(0, 0, r * 0.92, 0, Math.PI * 2);
      break;
    case "blue":
      ctx.moveTo(0, -r);
      ctx.bezierCurveTo(r * 0.35, -r * 0.6, r * 0.72, -r * 0.18, r * 0.72, r * 0.22);
      ctx.arc(0, r * 0.22, r * 0.72, 0, Math.PI, false);
      ctx.bezierCurveTo(-r * 0.72, -r * 0.18, -r * 0.35, -r * 0.6, 0, -r);
      ctx.closePath();
      break;
    case "green":
      polygon([[-0.62, -0.95], [0.62, -0.95], [0.95, -0.62], [0.95, 0.62], [0.62, 0.95], [-0.62, 0.95], [-0.95, 0.62], [-0.95, -0.62]]
        .map(([x, y]) => [x, y * 0.72] as [number, number]));
      break;
    case "red": {
      const corners = [0, 1, 2].map((k) => {
        const angle = -Math.PI / 2 + (k * 2 * Math.PI) / 3;
        return [Math.cos(angle) * r * 1.05, Math.sin(angle) * r * 1.05 + r * 0.14];
      });
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (let k = 0; k < 3; k += 1) {
        const [ax, ay] = corners[k];
        const [bx, by] = corners[(k + 1) % 3];
        const mx = (ax + bx) / 2;
        const my = (ay + by) / 2;
        // Bow each side outward, as the 3D trillion does.
        ctx.quadraticCurveTo(mx + (mx - 0) * 0.35, my + (my - r * 0.14) * 0.35, bx, by);
      }
      ctx.closePath();
      break;
    }
    case "black":
      polygon(Array.from({ length: 6 }, (_, k) => {
        const angle = Math.PI / 6 + (k * Math.PI) / 3;
        return [Math.cos(angle) * 0.95, Math.sin(angle) * 0.95] as [number, number];
      }));
      break;
    case "gold":
      polygon(Array.from({ length: 10 }, (_, k) => {
        const angle = -Math.PI / 2 + (k * Math.PI) / 5;
        const radius = k % 2 === 0 ? 1 : 0.45;
        return [Math.cos(angle) * radius, Math.sin(angle) * radius + 0.08] as [number, number];
      }));
      break;
  }
}

// A gem badge: its glyph filled with the gem's color, edged in its shade, with an optional
// number in the gem's ink.
export function drawGem(ctx: Context, palette: Palette, color: Color, x: number, y: number, size: number, label?: string): void {
  const gem = palette.gem[color];
  ctx.save();
  ctx.translate(x, y);
  ctx.beginPath();
  glyphPath(ctx, color, size);
  const fill = ctx.createLinearGradient(0, -size / 2, 0, size / 2);
  fill.addColorStop(0, gem.css.hi);
  fill.addColorStop(0.55, gem.css.base);
  fill.addColorStop(1, gem.css.lo);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = Math.max(1.5, size * 0.06);
  ctx.strokeStyle = palette.css("paper-ink");
  ctx.stroke();
  if (label !== undefined) {
    ctx.fillStyle = gem.css.ink;
    ctx.font = `700 ${Math.round(size * 0.56)}px ${SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    // Pointed glyphs hold their number lower, in their widest part.
    const drop = color === "blue" || color === "red" ? size * 0.12 : color === "gold" ? size * 0.06 : 0;
    ctx.fillText(label, 0, drop + size * 0.03);
  }
  ctx.restore();
}

function roundedRect(ctx: Context, x: number, y: number, width: number, height: number, radius: number): void {
  ctx.beginPath();
  ctx.roundRect(x, y, width, height, radius);
}

function canvas(width: number, height: number): { canvas: HTMLCanvasElement; ctx: Context } {
  const node = document.createElement("canvas");
  node.width = width;
  node.height = height;
  const ctx = node.getContext("2d");
  if (!ctx) throw new Error("2D canvas unavailable");
  return { canvas: node, ctx };
}

function texture(node: HTMLCanvasElement, anisotropy: number): Texture {
  const result = new CanvasTexture(node);
  result.colorSpace = SRGBColorSpace;
  result.anisotropy = anisotropy;
  result.minFilter = LinearMipmapLinearFilter;
  return result;
}

const ROMAN = ["", "I", "II", "III"];

export function drawCardFront(ctx: Context, palette: Palette, card: Card): void {
  const { width: w, height: h } = CARD_PX;
  const gem = palette.gem[card.bonus];
  const radius = w * 0.06;
  ctx.clearRect(0, 0, w, h);
  // Paper.
  roundedRect(ctx, 0, 0, w, h, radius);
  const paper = ctx.createLinearGradient(0, 0, 0, h);
  paper.addColorStop(0, palette.css("parchment"));
  paper.addColorStop(1, palette.css("parchment-shade"));
  ctx.fillStyle = paper;
  ctx.fill();
  ctx.save();
  ctx.clip();
  // The bonus band: the part a cascade leaves visible, so it carries points and bonus.
  // The band fits the strip a cascade leaves showing (layout CASCADE_STEP of the card).
  const band = h * 0.2;
  const bandFill = ctx.createLinearGradient(0, 0, w, band);
  bandFill.addColorStop(0, gem.css.hi);
  bandFill.addColorStop(0.6, gem.css.base);
  bandFill.addColorStop(1, gem.css.lo);
  ctx.fillStyle = bandFill;
  ctx.fillRect(0, 0, w, band);
  // Facet glints across the band.
  ctx.globalAlpha = 0.16;
  ctx.strokeStyle = gem.css.hi;
  ctx.lineWidth = 3;
  for (let x = -band; x < w; x += 46) {
    ctx.beginPath();
    ctx.moveTo(x, band);
    ctx.lineTo(x + band, 0);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = palette.css("edge");
  ctx.fillRect(0, band - 3, w, 3);
  // A jeweller's hallmark in the paper, away from the price at the lower left.
  ctx.globalAlpha = 0.12;
  ctx.translate(w * 0.72, h * 0.43);
  ctx.beginPath();
  glyphPath(ctx, card.bonus, w * 0.64);
  ctx.fillStyle = gem.css.lo;
  ctx.fill();
  ctx.restore();
  // Points, in the band's own ink.
  if (card.prestige > 0) {
    ctx.font = `700 ${Math.round(band * 0.9)}px ${SERIF}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 6;
    ctx.strokeStyle = palette.css("edge");
    ctx.strokeText(String(card.prestige), w * 0.07, band * 0.54);
    ctx.fillStyle = gem.css.ink;
    ctx.fillText(String(card.prestige), w * 0.07, band * 0.54);
  }
  drawGem(ctx, palette, card.bonus, w * 0.83, band * 0.5, band * 0.68);
  // Set the price like stones in the lower corner. At most two rows keep even
  // a four-color price large, without borrowing the whole face for a grid.
  const costs = BONUS_COLORS.map((color, index) => [color, card.cost[index]] as const).filter(([, n]) => n > 0);
  const columns = Math.ceil(costs.length / 2);
  const rows = Math.ceil(costs.length / columns);
  const size = w * 0.36;
  const pitch = size * 1.08;
  costs.forEach(([color, count], index) => {
    const x = w * 0.06 + size / 2 + (index % columns) * pitch;
    const y = h * 0.87 - size / 2 - (rows - 1 - Math.floor(index / columns)) * pitch;
    drawGem(ctx, palette, color, x, y, size, String(count));
  });
  // Tier and catalog number, as the log names cards.
  ctx.fillStyle = palette.css("paper-ink");
  ctx.globalAlpha = 0.6;
  ctx.textAlign = "right";
  ctx.textBaseline = "alphabetic";
  ctx.font = `600 ${Math.round(w * 0.07)}px ${SERIF}`;
  ctx.fillText(`${ROMAN[card.tier]}  ·  #${card.id}`, w * 0.93, h * 0.96);
  ctx.globalAlpha = 1;
}

export function drawCardBack(ctx: Context, palette: Palette, tier: number): void {
  const { width: w, height: h } = CARD_PX;
  const radius = w * 0.06;
  ctx.clearRect(0, 0, w, h);
  roundedRect(ctx, 0, 0, w, h, radius);
  ctx.fillStyle = palette.css("lapis-900");
  ctx.fill();
  ctx.save();
  ctx.clip();
  // A lattice of facets.
  ctx.strokeStyle = palette.css("lapis-700");
  ctx.globalAlpha = 0.5;
  ctx.lineWidth = 2;
  for (let k = -h; k < w + h; k += 34) {
    ctx.beginPath();
    ctx.moveTo(k, 0);
    ctx.lineTo(k - h, h);
    ctx.moveTo(k - h, 0);
    ctx.lineTo(k, h);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.restore();
  ctx.strokeStyle = palette.css("pyrite");
  ctx.lineWidth = 5;
  roundedRect(ctx, w * 0.06, w * 0.06, w * 0.88, h - w * 0.12, radius * 0.6);
  ctx.stroke();
  ctx.lineWidth = 2;
  roundedRect(ctx, w * 0.09, w * 0.09, w * 0.82, h - w * 0.18, radius * 0.5);
  ctx.stroke();
  // The tier as gold gems across the middle.
  for (let k = 0; k < tier; k += 1) {
    drawGem(ctx, palette, "gold", w / 2 + (k - (tier - 1) / 2) * w * 0.2, h / 2, w * 0.16);
  }
  ctx.fillStyle = palette.css("pyrite");
  ctx.font = `600 ${Math.round(w * 0.075)}px ${SERIF}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("LAPIS", w / 2, h * 0.78);
}

export function drawNoble(ctx: Context, palette: Palette, noble: Noble): void {
  const s = NOBLE_PX;
  ctx.clearRect(0, 0, s, s);
  roundedRect(ctx, 0, 0, s, s, s * 0.08);
  const face = ctx.createRadialGradient(s * 0.5, s * 0.35, s * 0.05, s * 0.5, s * 0.5, s * 0.75);
  face.addColorStop(0, palette.css("parchment"));
  face.addColorStop(1, palette.css("noble-face"));
  ctx.fillStyle = face;
  ctx.fill();
  // A crown.
  ctx.save();
  ctx.translate(s * 0.62, s * 0.3);
  ctx.beginPath();
  const c = s * 0.2;
  ctx.moveTo(-c, c * 0.45);
  ctx.lineTo(-c, -c * 0.3);
  ctx.lineTo(-c * 0.5, c * 0.05);
  ctx.lineTo(0, -c * 0.55);
  ctx.lineTo(c * 0.5, c * 0.05);
  ctx.lineTo(c, -c * 0.3);
  ctx.lineTo(c, c * 0.45);
  ctx.closePath();
  ctx.fillStyle = palette.css("pyrite");
  ctx.fill();
  ctx.lineWidth = 3;
  ctx.strokeStyle = palette.css("paper-ink");
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = palette.css("paper-ink");
  ctx.font = `700 ${Math.round(s * 0.26)}px ${SERIF}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(String(noble.prestige), s * 0.1, s * 0.22);
  // Requirements: a little card of each color with its count.
  const needs = BONUS_COLORS.map((color, index) => [color, noble.requirements[index]] as const).filter(([, n]) => n > 0);
  const cw = s * 0.22;
  const ch = cw * 1.3;
  needs.forEach(([color, count], k) => {
    const x = s * 0.08 + k * (cw + s * 0.04);
    const y = s * 0.88 - ch;
    const gem = palette.gem[color];
    roundedRect(ctx, x, y, cw, ch, cw * 0.14);
    ctx.fillStyle = gem.css.base;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = palette.css("paper-ink");
    ctx.stroke();
    ctx.fillStyle = gem.css.ink;
    ctx.font = `700 ${Math.round(cw * 0.62)}px ${SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(count), x + cw / 2, y + ch * 0.62);
    ctx.save();
    ctx.translate(x + cw / 2, y + ch * 0.2);
    ctx.beginPath();
    glyphPath(ctx, color, cw * 0.32);
    ctx.fillStyle = gem.css.ink;
    ctx.fill();
    ctx.restore();
  });
}

// The felt under a warm pool of light, with a fine grain.
export function drawFelt(ctx: Context, palette: Palette, size: number): void {
  const pool = ctx.createRadialGradient(size / 2, size * 0.47, size * 0.04, size / 2, size / 2, size * 0.5);
  pool.addColorStop(0, palette.css("felt-lit"));
  pool.addColorStop(0.55, palette.css("felt"));
  pool.addColorStop(1, palette.css("felt-rim"));
  ctx.fillStyle = pool;
  ctx.fillRect(0, 0, size, size);
  const image = ctx.getImageData(0, 0, size, size);
  const data = image.data;
  // A fixed generator keeps the grain identical across loads.
  let seed = 0x2f6b3c1d;
  for (let i = 0; i < data.length; i += 4) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const grain = ((seed >>> 24) - 128) * 0.05;
    data[i] += grain;
    data[i + 1] += grain;
    data[i + 2] += grain;
  }
  ctx.putImageData(image, 0, 0);
}

// Textures by identity, drawn once: a game shows at most every card once.
export class Faces {
  private readonly cards = new Map<number, Texture>();
  private readonly backs = new Map<number, Texture>();
  private readonly nobles = new Map<number, Texture>();

  constructor(private readonly palette: Palette, private readonly anisotropy: number) {}

  card(card: Card): Texture {
    return this.cached(this.cards, card.id, CARD_PX.width, CARD_PX.height, (ctx) => drawCardFront(ctx, this.palette, card));
  }

  back(tier: number): Texture {
    return this.cached(this.backs, tier, CARD_PX.width, CARD_PX.height, (ctx) => drawCardBack(ctx, this.palette, tier));
  }

  noble(noble: Noble): Texture {
    return this.cached(this.nobles, noble.id, NOBLE_PX, NOBLE_PX, (ctx) => drawNoble(ctx, this.palette, noble));
  }

  felt(size: number): Texture {
    const { canvas: node, ctx } = canvas(size, size);
    drawFelt(ctx, this.palette, size);
    return texture(node, this.anisotropy);
  }

  dispose(): void {
    for (const map of [this.cards, this.backs, this.nobles]) {
      for (const item of map.values()) item.dispose();
      map.clear();
    }
  }

  private cached(map: Map<number, Texture>, key: number, width: number, height: number, draw: (ctx: Context) => void): Texture {
    let result = map.get(key);
    if (!result) {
      const { canvas: node, ctx } = canvas(width, height);
      draw(ctx);
      result = texture(node, this.anisotropy);
      map.set(key, result);
    }
    return result;
  }
}
