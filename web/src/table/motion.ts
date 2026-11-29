// Motion: springs for touch response (hover, press, tilt, lift) and timed flights for pieces
// moving between places. Both settle to rest, so the table stops drawing once still.

import { Quaternion, Vector3 } from "three";

// A critically damped spring toward `target`; `stiffness` is its angular frequency (1/s).
export class Spring {
  value: number;
  target: number;
  private velocity = 0;

  constructor(value = 0, private readonly stiffness = 18) {
    this.value = value;
    this.target = value;
  }

  get moving(): boolean {
    return Math.abs(this.target - this.value) > 1e-4 || Math.abs(this.velocity) > 1e-3;
  }

  // Advances by `dt` seconds; true while still moving.
  step(dt: number): boolean {
    const w = this.stiffness;
    const offset = this.value - this.target;
    // Exact critically damped solution over the step, stable at any frame time.
    const decay = Math.exp(-w * dt);
    const next = (offset + (this.velocity + w * offset) * dt) * decay;
    this.velocity = (this.velocity - (this.velocity + w * offset) * w * dt) * decay;
    this.value = this.target + next;
    if (!this.moving) {
      this.value = this.target;
      this.velocity = 0;
      return false;
    }
    return true;
  }

  snap(value: number): void {
    this.value = value;
    this.target = value;
    this.velocity = 0;
  }
}

export interface Placement {
  position: Vector3;
  quaternion: Quaternion;
  scale: number;
}

export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const easeOutBack = (t: number) => 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2;

// A piece travelling from one placement to another along an arc, landing with a small
// settle; `delay` staggers pieces moving together.
export class Flight {
  private elapsed: number;

  constructor(
    private readonly from: Placement,
    private readonly to: Placement,
    private readonly duration: number,
    private readonly arc: number,
    delay = 0,
  ) {
    this.elapsed = -delay;
  }

  get done(): boolean {
    return this.elapsed >= this.duration;
  }

  // Advances by `dt` seconds and writes the in-flight placement into `out`.
  step(dt: number, out: Placement): void {
    this.elapsed = Math.min(this.duration, this.elapsed + dt);
    const t = Math.max(0, this.elapsed) / this.duration;
    const travel = easeInOut(t);
    out.position.lerpVectors(this.from.position, this.to.position, travel);
    out.position.y += Math.sin(Math.PI * Math.min(1, t * 1.08)) * this.arc;
    out.quaternion.slerpQuaternions(this.from.quaternion, this.to.quaternion, Math.min(1, easeOutBack(t)));
    out.scale = this.from.scale + (this.to.scale - this.from.scale) * travel;
  }
}
