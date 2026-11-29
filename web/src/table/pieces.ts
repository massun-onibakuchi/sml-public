// The pieces as three.js objects: geometry from the three-live compiled GLB (pieces.glb),
// materials from the palette, printed faces from faces.ts.

import {
  BufferGeometry, Color as ThreeColor, DoubleSide, Group, Mesh, MeshBasicMaterial, MeshPhysicalMaterial,
  MeshStandardMaterial, RingGeometry, Shape, ShapeGeometry, type Material, type Object3D, type Texture,
} from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { PIECE_NAMES } from "../../pieces/pieces.mjs";
import type { Faces } from "./faces.ts";
import { CARD_HEIGHT, CARD_WIDTH } from "./layout.ts";
import { COLORS, GOLD, type Card, type Color, type Noble } from "./model.ts";
import type { Palette } from "./palette.ts";

// Heights of the compiled slabs' top faces, and where a gem rests in its chip's well.
const CARD_TOP = 0.014;
const NOBLE_TOP = 0.054;
const GEM_SEAT = 0.088;
const DECK_CARD = 0.0065;

export type Signal = "accent" | "ok" | "caution" | "danger";

function roundedShape(width: number, height: number, radius: number): Shape {
  const w = width / 2;
  const h = height / 2;
  const shape = new Shape();
  shape.moveTo(-w + radius, -h);
  shape.lineTo(w - radius, -h);
  shape.absarc(w - radius, -h + radius, radius, -Math.PI / 2, 0, false);
  shape.lineTo(w, h - radius);
  shape.absarc(w - radius, h - radius, radius, 0, Math.PI / 2, false);
  shape.lineTo(-w + radius, h);
  shape.absarc(-w + radius, h - radius, radius, Math.PI / 2, Math.PI, false);
  shape.lineTo(-w, -h + radius);
  shape.absarc(-w + radius, -h + radius, radius, Math.PI, Math.PI * 1.5, false);
  return shape;
}

// A flat rounded rectangle lying on the table whose UVs span its box: printed faces.
function faceGeometry(width: number, height: number, radius: number): BufferGeometry {
  const geometry = new ShapeGeometry(roundedShape(width, height, radius), 6);
  const position = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  for (let i = 0; i < position.count; i += 1) {
    uv.setXY(i, (position.getX(i) + width / 2) / width, (position.getY(i) + height / 2) / height);
  }
  return geometry.rotateX(-Math.PI / 2);
}

// A halo: a flat plate just outside a card-like piece, showing around its edge.
function haloGeometry(width: number, height: number, radius: number): BufferGeometry {
  const pad = 0.07;
  return new ShapeGeometry(roundedShape(width + 2 * pad, height + 2 * pad, radius + pad), 6).rotateX(-Math.PI / 2);
}

export class Kit {
  private readonly geometry: Record<string, BufferGeometry>;
  private readonly chipBody: Material[];
  private readonly chipInlay: Material[];
  private readonly gem: Material[];
  private readonly paperEdge: Material;
  private readonly nobleEdge: Material;
  private readonly front: BufferGeometry;
  private readonly back: BufferGeometry;
  private readonly nobleFace: BufferGeometry;
  private readonly cardHalo: BufferGeometry;
  private readonly nobleHalo: BufferGeometry;
  private readonly chipHalo: BufferGeometry;
  private readonly signals: Record<Signal, ThreeColor>;
  private readonly owned: { dispose(): void }[] = [];

  private constructor(meshes: Map<string, Mesh>, private readonly palette: Palette, private readonly faces: Faces) {
    this.geometry = Object.fromEntries(PIECE_NAMES.map((name) => {
      const mesh = meshes.get(name);
      if (!mesh) throw new Error(`pieces.glb lacks ${name}`);
      return [name, mesh.geometry];
    }));
    this.chipBody = COLORS.map((name, index) => new MeshPhysicalMaterial({
      color: palette.gem[name].base, roughness: index === GOLD ? 0.32 : 0.46,
      metalness: index === GOLD ? 0.6 : 0, clearcoat: 0.7, clearcoatRoughness: 0.28,
    }));
    this.chipInlay = COLORS.map((name) => new MeshStandardMaterial({ color: palette.gem[name].ink, roughness: 0.5 }));
    this.gem = COLORS.map((name, index) => {
      const gem = palette.gem[name];
      return new MeshPhysicalMaterial({
        color: gem.base.clone().lerp(gem.hi, 0.35), roughness: 0.1, metalness: index === GOLD ? 0.9 : 0.05,
        flatShading: true, clearcoat: 1, clearcoatRoughness: 0.05,
        iridescence: name === "white" ? 0.6 : 0.2, iridescenceIOR: 1.6,
        emissive: gem.base, emissiveIntensity: name === "black" ? 0.02 : 0.1, envMapIntensity: 1.6,
      });
    });
    this.paperEdge = new MeshStandardMaterial({ color: palette.color("parchment-shade"), roughness: 0.85 });
    this.nobleEdge = new MeshStandardMaterial({ color: palette.color("noble-face"), roughness: 0.75 });
    this.front = faceGeometry(CARD_WIDTH, CARD_HEIGHT, 0.06);
    this.back = this.front.clone().rotateX(Math.PI);
    this.nobleFace = faceGeometry(1, 1, 0.08);
    this.cardHalo = haloGeometry(CARD_WIDTH, CARD_HEIGHT, 0.06);
    this.nobleHalo = haloGeometry(1, 1, 0.08);
    this.chipHalo = new RingGeometry(0.4, 0.5, 48).rotateX(-Math.PI / 2);
    this.signals = {
      accent: palette.color("accent"), ok: palette.color("ok"), caution: palette.color("caution"), danger: palette.color("danger"),
    };
    this.owned.push(...this.chipBody, ...this.chipInlay, ...this.gem, this.paperEdge, this.nobleEdge,
      this.front, this.back, this.nobleFace, this.cardHalo, this.nobleHalo, this.chipHalo);
  }

  static async load(url: string, palette: Palette, faces: Faces): Promise<Kit> {
    const gltf = await new GLTFLoader().loadAsync(url);
    const meshes = new Map<string, Mesh>();
    gltf.scene.traverse((node) => {
      if ((node as Mesh).isMesh) meshes.set(node.name, node as Mesh);
    });
    return new Kit(meshes, palette, faces);
  }

  chip(color: number): Group {
    const root = new Group();
    const body = new Mesh(this.geometry["chip-body"], this.chipBody[color]);
    const inlay = new Mesh(this.geometry["chip-inlay"], this.chipInlay[color]);
    const gem = new Mesh(this.geometry[`gem-${COLORS[color]}`], this.gem[color]);
    gem.position.y = GEM_SEAT;
    gem.scale.setScalar(0.92);
    for (const mesh of [body, inlay, gem]) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      root.add(mesh);
    }
    return root;
  }

  // A card showing `card`, or its tier's back when hidden; its own back faces down.
  card(card: Card | null, tier: number): Group {
    const root = new Group();
    const body = new Mesh(this.geometry.card, this.paperEdge);
    body.castShadow = true;
    body.receiveShadow = true;
    const front = new Mesh(this.front, new MeshStandardMaterial({ roughness: 0.62, map: card ? this.faces.card(card) : this.faces.back(tier) }));
    front.position.y = CARD_TOP + 0.0006;
    front.receiveShadow = true;
    const back = new Mesh(this.back, new MeshStandardMaterial({ roughness: 0.55, map: this.faces.back(tier) }));
    back.position.y = -0.0006;
    root.add(body, front, back);
    return root;
  }

  noble(noble: Noble): Group {
    const root = new Group();
    const body = new Mesh(this.geometry.noble, this.nobleEdge);
    body.castShadow = true;
    body.receiveShadow = true;
    const face = new Mesh(this.nobleFace, new MeshStandardMaterial({ roughness: 0.6, map: this.faces.noble(noble) }));
    face.position.y = NOBLE_TOP + 0.0006;
    face.receiveShadow = true;
    root.add(body, face);
    return root;
  }

  // A deck: a stack of backs whose height follows its count.
  deck(tier: number): { root: Group; setCount(count: number): void } {
    const root = new Group();
    const body = new Mesh(this.geometry.card, this.paperEdge);
    body.castShadow = true;
    body.receiveShadow = true;
    const top = new Mesh(this.front, new MeshStandardMaterial({ roughness: 0.55, map: this.faces.back(tier) }));
    root.add(body, top);
    const setCount = (count: number) => {
      root.visible = count > 0;
      const height = Math.max(CARD_TOP, count * DECK_CARD);
      body.scale.y = height / CARD_TOP;
      top.position.y = height + 0.0006;
    };
    return { root, setCount };
  }

  // A signal halo under a piece; its opacity is set per frame.
  halo(kind: "card" | "noble" | "chip"): Mesh<BufferGeometry, MeshBasicMaterial> {
    const geometry = kind === "card" ? this.cardHalo : kind === "noble" ? this.nobleHalo : this.chipHalo;
    const material = new MeshBasicMaterial({
      color: this.signals.accent, transparent: true, opacity: 0, depthWrite: false, toneMapped: false, side: DoubleSide,
    });
    const mesh = new Mesh(geometry, material);
    mesh.position.y = 0.003;
    mesh.renderOrder = 1;
    mesh.visible = false;
    return mesh;
  }

  signal(kind: Signal): ThreeColor {
    return this.signals[kind];
  }

  feltTexture(size: number): Texture {
    return this.faces.felt(size);
  }

  dispose(root: Object3D): void {
    // Per-piece materials (faces, halos) belong to their objects; shared ones to the kit.
    root.traverse((node) => {
      const mesh = node as Mesh;
      if (!mesh.isMesh) return;
      const material = mesh.material as Material;
      if (!this.owned.includes(material)) material.dispose();
    });
  }

  disposeAll(): void {
    for (const item of this.owned) item.dispose();
    for (const geometry of Object.values(this.geometry)) geometry.dispose();
    this.faces.dispose();
  }
}

