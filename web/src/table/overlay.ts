// DOM elements placed over pieces' projected boxes: real buttons for keyboard and screen
// readers, crisp labels.

import { Vector3 } from "three";
import type { Stage } from "./stage.ts";

export interface Box {
  x: number;
  z: number;
  halfX: number;
  halfZ: number;
  height: number;
  bottom?: number;
  yaw?: number;
}

interface Placed {
  node: HTMLElement;
  box: Box | null;
  // Marks the box's top centre instead of covering it.
  point: boolean;
  // Right-aligned below its point, pushed back inside the table.
  contain: boolean;
  used: boolean;
}

export class Overlay {
  readonly root: HTMLElement;
  private readonly placed = new Map<string, Placed>();
  private readonly groups = new Map<string, HTMLElement>();
  private readonly corner = new Vector3();
  private readonly screen = { x: 0, y: 0 };

  constructor(host: HTMLElement, private readonly stage: Stage) {
    this.root = document.createElement("div");
    this.root.className = "table-overlay";
    host.append(this.root);
  }

  // Anything not claimed before `end` is removed.
  begin(): void {
    for (const item of this.placed.values()) item.used = false;
  }

  // Takes no space itself.
  group(key: string, testid: string): HTMLElement {
    let node = this.groups.get(key);
    if (!node) {
      node = document.createElement("div");
      node.className = "table-group";
      node.dataset.testid = testid;
      this.root.append(node);
      this.groups.set(key, node);
    }
    return node;
  }

  claim<T extends HTMLElement>(key: string, make: () => T, options: { parent?: HTMLElement; point?: boolean; contain?: boolean } = {}): T {
    let item = this.placed.get(key);
    if (!item) {
      item = { node: make(), box: null, point: options.point ?? false, contain: options.contain ?? false, used: true };
      this.placed.set(key, item);
    }
    const parent = options.parent ?? this.root;
    if (item.node.parentElement !== parent) parent.append(item.node);
    item.used = true;
    return item.node as T;
  }

  place(key: string, box: Box): void {
    const item = this.placed.get(key);
    if (item) item.box = box;
  }

  end(): void {
    for (const [key, item] of this.placed) {
      if (item.used) continue;
      item.node.remove();
      this.placed.delete(key);
    }
  }

  node(key: string): HTMLElement | undefined {
    return this.placed.get(key)?.node;
  }

  keyOf(target: EventTarget | null): string | null {
    for (const [key, item] of this.placed) {
      if (target instanceof Node && item.node.contains(target)) return key;
    }
    return null;
  }

  layout(): void {
    for (const item of this.placed.values()) {
      if (!item.box) continue;
      const box = item.box;
      if (item.point) {
        this.corner.set(box.x, box.height, box.z);
        this.stage.project(this.corner, this.screen);
        let { x, y } = this.screen;
        if (item.contain) {
          const margin = 6;
          const { offsetWidth: width, offsetHeight: height } = item.node;
          x = Math.max(margin, Math.min(x - width, this.root.clientWidth - width - margin));
          y = Math.max(margin, Math.min(y + margin, this.root.clientHeight - height - margin));
        }
        item.node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
        continue;
      }
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      const cos = Math.cos(box.yaw ?? 0);
      const sin = Math.sin(box.yaw ?? 0);
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const dx = sx * box.halfX;
          const dz = sz * box.halfZ;
          for (const y of [box.bottom ?? 0, box.height]) {
            this.corner.set(box.x + dx * cos + dz * sin, y, box.z - dx * sin + dz * cos);
            this.stage.project(this.corner, this.screen);
            minX = Math.min(minX, this.screen.x);
            maxX = Math.max(maxX, this.screen.x);
            minY = Math.min(minY, this.screen.y);
            maxY = Math.max(maxY, this.screen.y);
          }
        }
      }
      const style = item.node.style;
      style.transform = `translate(${minX.toFixed(1)}px, ${minY.toFixed(1)}px)`;
      style.width = `${(maxX - minX).toFixed(1)}px`;
      style.height = `${(maxY - minY).toFixed(1)}px`;
    }
  }

  dispose(): void {
    this.root.remove();
    this.placed.clear();
    this.groups.clear();
  }
}
