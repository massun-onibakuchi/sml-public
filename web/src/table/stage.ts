// The renderer, camera, lights and felt, drawn only on demand: a frame is drawn when
// something asks for one and the loop stops as soon as nothing moves, so an idle table costs
// nothing while the AI searches. While an agent searches, frames are capped at 30 per second.

import {
  AmbientLight, DirectionalLight, HemisphereLight, Mesh, MeshStandardMaterial, NeutralToneMapping, PCFShadowMap,
  PerspectiveCamera, PlaneGeometry, PMREMGenerator, Scene, SRGBColorSpace, Vector3, WebGLRenderer, type Texture,
  type WebGLRenderTarget,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { Arrangement, Bounds } from "./layout.ts";
import { easeInOut, Spring } from "./motion.ts";
import type { Palette } from "./palette.ts";

// Seen from the shown seat: tilted over a landscape table, nearly overhead on a phone.
const PITCH: Record<Arrangement, number> = { wide: 0.48, tall: 0.22 };
// A longer lens keeps the far tier close in size to the front tier.
const FOV = 22;
const HEADROOM = 1.1;
// A drag turns the view this far at most before springing back.
const ORBIT = { yaw: 0.35, pitch: 0.18 };
const SEARCHING_FRAME_MS = 1000 / 30;
// Room kept around the framed table, in normalized device units.
const FIT_MARGIN = 0.04;

// Ticks run each frame; one returning true asks for another frame.
export type Ticker = (dt: number) => boolean;

export interface StageBudget {
  pixelRatio: number;
  shadowMapSize: number;
}

// Rendering within a phone's or laptop's means: fewer pixels and a smaller shadow map where
// memory or cores are few. The search shares this device.
export function stageBudget(): StageBudget {
  const memory = "deviceMemory" in navigator && typeof navigator.deviceMemory === "number" ? navigator.deviceMemory : Infinity;
  const modest = memory <= 4 || (navigator.hardwareConcurrency || 4) <= 4;
  return {
    pixelRatio: Math.min(window.devicePixelRatio || 1, modest ? 1.5 : 2),
    shadowMapSize: modest ? 1024 : 2048,
  };
}

export class Stage {
  readonly renderer: WebGLRenderer;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(FOV, 1, 0.5, 200);
  // Called after a frame in which the camera moved, so overlays can follow.
  onView: (() => void) | null = null;
  searching: () => boolean = () => false;

  private readonly tickers = new Set<Ticker>();
  private readonly key: DirectionalLight;
  private readonly felt: Mesh<PlaneGeometry, MeshStandardMaterial>;
  private readonly environment: WebGLRenderTarget;
  private readonly target = new Vector3();
  private readonly yaw = new Spring(0, 9);
  // A reframing in progress: from where to where, and how far along (0-1).
  private glide: { fromTarget: Vector3; fromDistance: number; toTarget: Vector3; toDistance: number; t: number } | null = null;
  private readonly tilt = new Spring(0, 9);
  private distance = 20;
  private pitch = PITCH.wide;
  private requested = false;
  private last = 0;
  private visible = true;
  private viewChanged = true;
  private readonly observer: IntersectionObserver;
  private width = 1;
  private height = 1;

  constructor(readonly canvas: HTMLCanvasElement, palette: Palette, private readonly budget: StageBudget) {
    this.renderer = new WebGLRenderer({
      canvas, antialias: budget.pixelRatio < 2, powerPreference: "low-power", stencil: false,
    });
    this.renderer.setPixelRatio(budget.pixelRatio);
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.toneMapping = NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    this.renderer.setClearColor(palette.color("felt-rim"));

    // A neutral studio for reflections in gems and glazes, prefiltered once.
    const pmrem = new PMREMGenerator(this.renderer);
    this.environment = pmrem.fromScene(new RoomEnvironment(), 0.04);
    pmrem.dispose();
    this.scene.environment = this.environment.texture;
    this.scene.environmentIntensity = 0.55;

    this.scene.add(new HemisphereLight(palette.color("light-fill"), palette.color("felt-rim"), 0.55));
    this.scene.add(new AmbientLight(palette.color("light-fill"), 0.12));
    this.key = new DirectionalLight(palette.color("light-key"), 2.1);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(budget.shadowMapSize, budget.shadowMapSize);
    this.key.shadow.radius = 3;
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.02;
    this.scene.add(this.key, this.key.target);

    this.felt = new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ roughness: 0.94, metalness: 0 }));
    this.felt.rotation.x = -Math.PI / 2;
    this.felt.receiveShadow = true;
    this.scene.add(this.felt);

    this.observer = new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (this.visible) this.invalidate();
    });
    this.observer.observe(canvas);
    this.tickers.add((dt) => this.cameraStep(dt));
  }

  setFelt(texture: Texture): void {
    this.felt.material.map = texture;
    this.felt.material.needsUpdate = true;
  }

  // Frames the table: fits `bounds` (with stack headroom) inside the canvas, gliding there
  // when `glide` (a zone grew) instead of cutting.
  frame(bounds: Bounds, arrangement: Arrangement, glide = false): void {
    const fromTarget = this.target.clone();
    const fromDistance = this.distance;
    this.glide = null;
    this.pitch = PITCH[arrangement];
    const cx = (bounds.minX + bounds.maxX) / 2;
    const cz = (bounds.minZ + bounds.maxZ) / 2;
    const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ);
    // The felt extends well past the pieces; its light pool sits under the table's center.
    this.felt.scale.set(span * 2.2, span * 2.2, 1);
    this.felt.position.set(cx, 0, cz);
    // The key light comes from the viewer's upper left and covers every piece with shadow.
    this.key.position.set(cx - span * 0.35, span * 0.9, cz + span * 0.45);
    this.key.target.position.set(cx, 0, cz);
    const shadow = this.key.shadow.camera;
    shadow.left = -span * 0.75;
    shadow.right = span * 0.75;
    shadow.top = span * 0.75;
    shadow.bottom = -span * 0.75;
    shadow.near = 1;
    shadow.far = span * 3;
    shadow.updateProjectionMatrix();

    const corners: Vector3[] = [];
    for (const x of [bounds.minX, bounds.maxX]) {
      for (const z of [bounds.minZ, bounds.maxZ]) {
        corners.push(new Vector3(x, 0, z), new Vector3(x, HEADROOM, z));
      }
    }
    this.target.set(cx, 0, cz);
    const margin = FIT_MARGIN;
    const probe = new Vector3();
    // Iteratively fit the distance and recenter on the projected bounds.
    for (let round = 0; round < 3; round += 1) {
      let near = 2;
      let far = 400;
      for (let k = 0; k < 40; k += 1) {
        this.distance = (near + far) / 2;
        this.place();
        const fits = corners.every((corner) => {
          probe.copy(corner).project(this.camera);
          return Math.abs(probe.x) <= 1 - margin && Math.abs(probe.y) <= 1 - margin;
        });
        if (fits) far = this.distance;
        else near = this.distance;
      }
      this.distance = far;
      this.place();
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const corner of corners) {
        probe.copy(corner).project(this.camera);
        minX = Math.min(minX, probe.x);
        maxX = Math.max(maxX, probe.x);
        minY = Math.min(minY, probe.y);
        maxY = Math.max(maxY, probe.y);
      }
      const halfHeight = Math.tan((FOV * Math.PI) / 360) * this.distance;
      const halfWidth = halfHeight * this.camera.aspect;
      this.target.x += ((minX + maxX) / 2) * halfWidth;
      this.target.z -= ((minY + maxY) / 2) * halfHeight / Math.cos(this.pitch);
    }
    if (glide) {
      this.glide = { fromTarget, fromDistance, toTarget: this.target.clone(), toDistance: this.distance, t: 0 };
      this.target.copy(fromTarget);
      this.distance = fromDistance;
    }
    this.place();
    this.viewChanged = true;
    this.invalidate();
  }

  // The canvas height at which a tall table framed at `width` CSS px fills its height too.
  heightFor(bounds: Bounds, width: number): number {
    let height = width * 2;
    const probe = new Vector3();
    for (let round = 0; round < 4; round += 1) {
      this.resize(width, height);
      this.frame(bounds, "tall");
      let minY = Infinity;
      let maxY = -Infinity;
      for (const x of [bounds.minX, bounds.maxX]) {
        for (const z of [bounds.minZ, bounds.maxZ]) {
          for (const y of [0, HEADROOM]) {
            probe.set(x, y, z).project(this.camera);
            minY = Math.min(minY, probe.y);
            maxY = Math.max(maxY, probe.y);
          }
        }
      }
      height = Math.round(height * (maxY - minY) / (2 * (1 - FIT_MARGIN)));
    }
    return height;
  }

  resize(width: number, height: number): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.renderer.setSize(this.width, this.height, false);
    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();
    this.viewChanged = true;
  }

  // Ends a reframing at once, at its final framing.
  cut(): void {
    if (!this.glide) return;
    this.target.copy(this.glide.toTarget);
    this.distance = this.glide.toDistance;
    this.glide = null;
    this.place();
    this.viewChanged = true;
    this.invalidate();
  }

  // A drag on the felt turns the view a little; release springs it back.
  orbit(dx: number, dy: number): void {
    this.yaw.target = Math.max(-ORBIT.yaw, Math.min(ORBIT.yaw, dx));
    this.tilt.target = Math.max(-ORBIT.pitch, Math.min(ORBIT.pitch, dy));
    this.invalidate();
  }

  // Projects a world point to CSS pixels in the canvas.
  project(point: Vector3, out: { x: number; y: number }): void {
    const probe = point.clone().project(this.camera);
    out.x = (probe.x + 1) / 2 * this.width;
    out.y = (1 - probe.y) / 2 * this.height;
  }

  add(ticker: Ticker): void {
    this.tickers.add(ticker);
  }

  invalidate(): void {
    if (this.requested) return;
    this.requested = true;
    requestAnimationFrame(this.draw);
  }

  dispose(): void {
    this.observer.disconnect();
    this.tickers.clear();
    this.environment.dispose();
    this.felt.geometry.dispose();
    this.felt.material.dispose();
    this.felt.material.map?.dispose();
    this.renderer.dispose();
  }

  private place(): void {
    const pitch = this.pitch + this.tilt.value;
    const yaw = this.yaw.value;
    const flat = Math.sin(pitch) * this.distance;
    this.camera.position.set(
      this.target.x + Math.sin(yaw) * flat,
      this.target.y + Math.cos(pitch) * this.distance,
      this.target.z + Math.cos(yaw) * flat,
    );
    // Up on screen is away from the viewer across the table, also when looking straight down.
    this.camera.up.set(-Math.sin(yaw), 0, -Math.cos(yaw));
    this.camera.lookAt(this.target);
    this.camera.updateMatrixWorld();
  }

  private cameraStep(dt: number): boolean {
    const turning = this.yaw.step(dt);
    let moving = this.tilt.step(dt) || turning;
    const glide = this.glide;
    if (glide) {
      glide.t = Math.min(1, glide.t + dt / 0.8);
      const k = easeInOut(glide.t);
      this.target.lerpVectors(glide.fromTarget, glide.toTarget, k);
      this.distance = glide.fromDistance + (glide.toDistance - glide.fromDistance) * k;
      if (glide.t >= 1) this.glide = null;
      else moving = true;
    }
    if (moving || glide || this.yaw.value !== 0 || this.tilt.value !== 0) {
      this.place();
      this.viewChanged = true;
    }
    return moving;
  }

  private readonly draw = (now: number) => {
    this.requested = false;
    if (!this.visible || this.canvas.clientWidth === 0) return;
    // While an agent searches, hold animation to 30 frames a second.
    if (this.searching() && now - this.last < SEARCHING_FRAME_MS - 1) {
      this.invalidate();
      return;
    }
    const gap = now - this.last;
    const dt = gap > 100 ? 1 / 60 : gap / 1000;
    this.last = now;
    let active = false;
    for (const tick of this.tickers) active = tick(dt) || active;
    this.renderer.render(this.scene, this.camera);
    if (this.viewChanged) {
      this.viewChanged = false;
      this.onView?.();
    }
    if (active) this.invalidate();
  };
}
