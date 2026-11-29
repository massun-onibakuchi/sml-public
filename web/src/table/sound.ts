// Touch feedback: short synthesized sounds (no audio files) and, where supported, a tap of
// vibration. Audio starts only after the player's first touch of the table, as browsers
// require, and stays quiet when effects are off.

export type Cue = "pick" | "land" | "slide" | "flip" | "reject" | "noble" | "win";

export class Effects {
  enabled = true;
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private noise: AudioBuffer | null = null;

  // Called from a user gesture: creates or resumes the audio context.
  unlock(): void {
    if (!this.enabled) return;
    if (!this.context) {
      if (typeof AudioContext === "undefined") return;
      this.context = new AudioContext();
      this.master = this.context.createGain();
      this.master.gain.value = 0.32;
      this.master.connect(this.context.destination);
      const length = Math.floor(this.context.sampleRate * 0.4);
      this.noise = this.context.createBuffer(1, length, this.context.sampleRate);
      const data = this.noise.getChannelData(0);
      for (let i = 0; i < length; i += 1) data[i] = Math.random() * 2 - 1;
    }
    if (this.context.state === "suspended") void this.context.resume();
  }

  // A cue, `delay` seconds from now; `variety` detunes repeated cues slightly.
  play(cue: Cue, delay = 0, variety = Math.random()): void {
    const context = this.context;
    if (!this.enabled || !context || !this.master || context.state !== "running") return;
    const at = context.currentTime + delay;
    switch (cue) {
      case "pick":
        this.click(at, 2600 + variety * 700, 0.05, 0.5);
        break;
      case "land":
        // Glazed clay on clay: two close clacks.
        this.click(at, 3200 + variety * 900, 0.045, 0.7);
        this.click(at + 0.028, 2400 + variety * 600, 0.04, 0.45);
        break;
      case "slide":
        this.swish(at, 0.22, 1800, 600, 0.35);
        break;
      case "flip":
        this.swish(at, 0.09, 4200, 1600, 0.4);
        break;
      case "reject":
        this.tone(at, 150, 0.14, 0.5, "sine");
        break;
      case "noble":
        for (const [k, frequency] of [784, 1175, 1568].entries()) this.tone(at + k * 0.07, frequency, 0.5, 0.18, "triangle");
        break;
      case "win":
        for (const [k, frequency] of [523, 659, 784, 1047, 1319].entries()) this.tone(at + k * 0.09, frequency, 0.7, 0.16, "triangle");
        break;
    }
  }

  // A short vibration on phones that offer it.
  buzz(ms: number): void {
    if (this.enabled && "vibrate" in navigator) navigator.vibrate(ms);
  }

  dispose(): void {
    void this.context?.close();
    this.context = null;
  }

  // A resonant tick of filtered noise.
  private click(at: number, frequency: number, length: number, level: number): void {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = this.noise;
    const filter = context.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.value = frequency;
    filter.Q.value = 9;
    const gain = context.createGain();
    gain.gain.setValueAtTime(level, at);
    gain.gain.exponentialRampToValueAtTime(0.001, at + length);
    source.connect(filter).connect(gain).connect(this.master!);
    source.start(at, Math.random() * 0.2, length + 0.02);
  }

  // Noise swept through a low-pass: paper sliding or flipping.
  private swish(at: number, length: number, from: number, to: number, level: number): void {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = this.noise;
    const filter = context.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(from, at);
    filter.frequency.exponentialRampToValueAtTime(to, at + length);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0.001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + length * 0.3);
    gain.gain.exponentialRampToValueAtTime(0.001, at + length);
    source.connect(filter).connect(gain).connect(this.master!);
    source.start(at, 0, length + 0.02);
  }

  private tone(at: number, frequency: number, length: number, level: number, type: OscillatorType): void {
    const context = this.context!;
    const oscillator = context.createOscillator();
    oscillator.type = type;
    oscillator.frequency.value = frequency;
    const gain = context.createGain();
    gain.gain.setValueAtTime(0.001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.001, at + length);
    oscillator.connect(gain).connect(this.master!);
    oscillator.start(at);
    oscillator.stop(at + length + 0.02);
  }
}
