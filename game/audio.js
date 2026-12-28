// All sounds are made here with the Web Audio API. There are no sound files.
// drive() is called for every picture, event() for lap / countdown / finish, world() starts the sounds of a place.
// Every group has its own volume: music (music.js), world (rain, wind, birds), car, and short signals.
import { Band } from './music.js';
const VOL = { music: 70, world: 40, car: 60, signals: 70 };

class GameAudio {
  constructor() {
    this.ctx = null; this.song = null; this.on = true; this.vol = { ...VOL };
    try { this.on = localStorage.getItem('sound') !== 'off'; const v = JSON.parse(localStorage.getItem('volume') || '{}'); for (const k in VOL) if (v[k] >= 0 && v[k] <= 100) this.vol[k] = v[k]; } catch { /* private window */ }
  }
  // browsers allow sound only after the first click or key
  start() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    const C = this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.out = C.createGain(); this.out.gain.value = this.on ? 0.8 : 0;
    const lim = C.createDynamicsCompressor(); lim.threshold.value = -10; lim.ratio.value = 8;
    this.out.connect(lim).connect(C.destination);
    const bus = (k) => { const g = C.createGain(); g.gain.value = this.level(k); g.connect(this.out); return g; };
    this.music = bus('music'); this.fx = bus('signals'); this.carBus = bus('car'); this.worldBus = bus('world');
    this.amb = C.createGain(); this.amb.gain.value = 0; this.amb.connect(this.worldBus);
    const len = C.sampleRate * 2, b = this.noise = C.createBuffer(1, len, C.sampleRate), d = b.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    this.engine();
    if (this.want) this.play(this.want);
  }
  // 0..100 of a slider -> loudness (the ear hears in steps, not in a straight line)
  level(k) { return Math.pow(this.vol[k] / 100, 1.7) * { music: 1.25, world: 1.5, car: 1.3, signals: 1.5 }[k]; }
  setVolume(k, v) {
    this.vol[k] = Math.min(100, Math.max(0, +v || 0));
    try { localStorage.setItem('volume', JSON.stringify(this.vol)); } catch { /* private window */ }
    const g = { music: this.music, world: this.worldBus, car: this.carBus, signals: this.fx }[k]; if (g) g.gain.setTargetAtTime(this.level(k), this.ctx.currentTime, 0.04);
  }
  toggle() {
    this.on = !this.on;
    try { localStorage.setItem('sound', this.on ? 'on' : 'off'); } catch { /* private window */ }
    if (this.ctx) this.out.gain.setTargetAtTime(this.on ? 0.8 : 0, this.ctx.currentTime, 0.05);
    return this.on;
  }
  hiss(type, freq, q, gain, to) {
    const C = this.ctx, s = C.createBufferSource(); s.buffer = this.noise; s.loop = true;
    const f = C.createBiquadFilter(); f.type = type; f.frequency.value = freq; f.Q.value = q;
    const g = C.createGain(); g.gain.value = gain; s.connect(f).connect(g).connect(to); s.start(0, Math.random() * 2);
    return { f, g, s };
  }
  // ------------------------------------------------------------ the car
  engine() {
    const C = this.ctx, g = this.eg = C.createGain(); g.gain.value = 0; g.connect(this.carBus);
    const f = this.ef = C.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 500; f.Q.value = 2; f.connect(g);
    this.eo = [['sawtooth', 1, 0.34], ['square', 0.5, 0.2], ['sawtooth', 2.01, 0.12], ['sine', 7.1, 0.05]].map(([t, k, v]) => {
      const o = C.createOscillator(), a = C.createGain(); o.type = t; a.gain.value = v; o.connect(a).connect(f); o.start(); return [o, k];
    });
    this.tyre = this.hiss('bandpass', 1500, 5, 0, this.carBus);
    this.roll = this.hiss('lowpass', 260, 0.6, 0, this.carBus);
  }
  drive(p, s) {
    if (!this.ctx || !s) return;
    const t = this.ctx.currentTime, live = !s.paused && (s.phase === 'race' || s.phase === 'countdown' || p.v > 2), v = p.v / 57, load = s.speed / 100;
    const hz = 46 + v * 92 + load * 26;
    for (const [o, k] of this.eo) o.frequency.setTargetAtTime(hz * k, t, 0.06);
    this.ef.frequency.setTargetAtTime(320 + load * 1500 + v * 500, t, 0.08);
    this.eg.gain.setTargetAtTime(live ? 0.09 + load * 0.1 : 0, t, 0.09);
    const turn = Math.abs(p.wheel - 50) / 50 * v;
    this.tyre.g.gain.setTargetAtTime(live ? Math.max(0, turn - 0.42) * 0.32 : 0, t, 0.05);
    this.tyre.f.frequency.setTargetAtTime(1150 + turn * 700, t, 0.08);
    this.roll.g.gain.setTargetAtTime(live ? Math.min(0.4, v * 0.2) * (p.out ? 2.4 : 1) : 0, t, 0.08);
    this.roll.f.frequency.setTargetAtTime(p.out ? 520 : 230 + v * 120, t, 0.08);
  }
  quiet() { if (this.ctx) for (const g of [this.eg, this.tyre.g, this.roll.g]) g.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08); }
  // ------------------------------------------------------------ short sounds
  tone(freq, dur, type = 'sine', vol = 0.3, when = 0, slide = 0, to = this.fx) {
    const C = this.ctx, t = C.currentTime + when, o = C.createOscillator(), g = C.createGain();
    o.type = type; o.frequency.setValueAtTime(freq, t); if (slide) o.frequency.exponentialRampToValueAtTime(freq * slide, t + dur);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + 0.008); g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    o.connect(g).connect(to); o.start(t); o.stop(t + dur + 0.03);
  }
  burst(freq, dur, vol, when = 0, type = 'bandpass', to = this.fx) {
    const C = this.ctx, t = C.currentTime + when, s = C.createBufferSource(), f = C.createBiquadFilter(), g = C.createGain();
    s.buffer = this.noise; f.type = type; f.frequency.value = freq; f.Q.value = 1; g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    s.connect(f).connect(g).connect(to); s.start(t, Math.random()); s.stop(t + dur + 0.02);
  }
  event(kind) {
    if (!this.ctx) return;
    if (kind === 'count') this.tone(440, 0.28, 'square', 0.16);
    else if (kind === 'go') { this.tone(880, 0.7, 'square', 0.18); this.tone(1320, 0.7, 'sine', 0.14); }
    else if (kind === 'lap') { this.tone(784, 0.25, 'triangle', 0.3); this.tone(1047, 0.45, 'triangle', 0.3, 0.12); }
    else if (kind === 'best') [784, 988, 1175, 1568].forEach((f, i) => this.tone(f, 0.45, 'triangle', 0.28, i * 0.09));
    else if (kind === 'off') { this.tone(150, 0.35, 'sawtooth', 0.22, 0, 0.6); this.burst(500, 0.3, 0.3); }
    else if (kind === 'finish') [523, 659, 784, 1047, 1319].forEach((f, i) => { this.tone(f, 0.9, 'triangle', 0.24, i * 0.13); this.tone(f / 2, 0.9, 'sawtooth', 0.06, i * 0.13); });
    else if (kind === 'click') { this.tone(1250, 0.06, 'square', 0.07); this.burst(3200, 0.04, 0.12); }
    else if (kind === 'hover') this.tone(820, 0.035, 'sine', 0.05);
  }
  // ------------------------------------------------------------ the sound of each world
  world(id) {
    this.play(id); if (!this.ctx) { this.place = id; return; }
    this.leave(); const C = this.ctx, A = this.amb, L = this.live = [];
    const h = (...a) => { const x = this.hiss(...a, A); L.push(x.s); return x; };
    const wave = (param, base, depth, hz) => { const o = C.createOscillator(), g = C.createGain(); o.frequency.value = hz; g.gain.value = depth; param.value = base; o.connect(g).connect(param); o.start(); L.push(o); };
    if (id === 'neon') { wave(h('bandpass', 2300, 0.5, 0.03).g.gain, 0.028, 0.009, 0.13); h('lowpass', 420, 0.5, 0.05); wave(h('lowpass', 110, 1, 0.2).g.gain, 0.16, 0.06, 0.11); }
    if (id === 'canyon') { const w = h('bandpass', 420, 0.9, 0.22); wave(w.g.gain, 0.2, 0.13, 0.13); wave(w.f.frequency, 420, 170, 0.07); }
    if (id === 'frost') { const w = h('bandpass', 760, 2.2, 0.16); wave(w.g.gain, 0.13, 0.09, 0.17); wave(w.f.frequency, 760, 260, 0.09); h('lowpass', 200, 0.7, 0.16); }
    if (id === 'babel') { h('lowpass', 900, 0.4, 0.13); h('highpass', 3500, 0.4, 0.03); const w = h('bandpass', 380, 0.8, 0.1); wave(w.g.gain, 0.09, 0.06, 0.1); }
    if (id === 'jade' || id === 'sakura') h('lowpass', 500, 0.5, 0.05);
    const every = { jade: 2300, sakura: 1700, babel: 5200, canyon: 9000 }[id];
    if (every) { const bird = () => { if (this.on && !document.hidden) { const f = id === 'babel' || id === 'canyon' ? 1500 : 2500 + Math.random() * 1500, n = id === 'canyon' ? 1 : 2 + Math.random() * 4 | 0;
      for (let i = 0; i < n; i++) this.tone(f * (1 + Math.random() * 0.25), id === 'canyon' ? 0.8 : 0.11, 'sine', 0.035, i * 0.13, id === 'canyon' ? 0.62 : 0.7 + Math.random() * 0.7, A); }
      this.birds = setTimeout(bird, every * (0.5 + Math.random())); }; bird(); }
    A.gain.setTargetAtTime(1, C.currentTime, 0.6);
  }
  leave() {
    clearTimeout(this.birds); this.quiet();
    for (const n of this.live || []) { try { n.stop(); } catch { /* already stopped */ } } this.live = [];
  }
  // ------------------------------------------------------------ music
  play(id) {
    this.want = id; if (!this.ctx || this.song === id) return;
    const C = this.ctx, t = C.currentTime, old = this.fade; this.song = id; clearInterval(this.timer);
    if (old) { old.gain.cancelScheduledValues(t); old.gain.setTargetAtTime(0, t, 0.25); setTimeout(() => old.disconnect(), 2500); }
    this.fade = C.createGain(); this.fade.connect(this.music); const band = new Band(C, this.fade); band.song(id); let next = t + 0.25;
    this.timer = setInterval(() => { if (C.state !== 'running') return; if (next < C.currentTime - 0.3) next = C.currentTime + 0.05; while (next < C.currentTime + 0.35) { band.step(next); next += band.len; } }, 70);
  }
}
export const gameAudio = new GameAudio();
