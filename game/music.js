// The music of the game: one song for the menu and one for every world, written for this game.
// Every instrument is made with the Web Audio API. A pattern is a text with one sign for each 16th note:
// a number = a step of the scale, "." = nothing, "-" = keep the note. "|" and spaces are only for reading.
const midi = (n) => 440 * Math.pow(2, (n - 69) / 12);
const P = (s) => s.replace(/\|/g, ' ').trim().split(/\s+/);
export const SONGS = {
  // funky house, only in the menu
  menu: { bpm: 122, root: 50, scale: [0, 2, 3, 5, 7, 9, 10], chords: [0, 0, 3, 4], gain: 1,
    form: ['kh', 'khb', 'khbs', 'khbsl', 'khbsl', 'hbp', 'khbspl', 'khbspl'],
    k: { play: 'kick', line: 'x . . . x . . . x . . . x . . .' }, h: { play: 'house', line: 'h . o . c . o . h . o . c . o h' },
    b: { play: 'funk', oct: -2, chord: 1, line: '0 . . 0 . . 7 . 0 . 6 . 7 . 4 . | 0 . . 0 . . 7 . 0 . 9 . 7 . 5 6' },
    s: { play: 'brass', chord: 1, line: '. . . . . . x . . x . . . . . . | . . x . . . x . . . . . x . . .' }, p: { play: 'pad', chord: 1 },
    l: { play: 'square', oct: 1, line: '4 . 4 6 . 4 . 3 . 2 . 0 - - . . | 4 . 4 6 . 7 . 6 . 4 - - . . . . | 5 . 5 7 . 5 . 4 . 3 . 5 - - . . | 6 . 4 . 3 . 2 . 3 - - - 0 - - -' } },
  // dark synthwave
  neon: { bpm: 100, root: 40, scale: [0, 2, 3, 5, 7, 8, 10], chords: [0, 5, 2, 6], gain: 1,
    form: ['ab', 'abp', 'abpk', 'abpkl', 'abpkl', 'ap', 'abpkm', 'abpkm'],
    k: { play: 'retro', line: 'k . h . s . h . k . k . s . h h' }, b: { play: 'synthbass', oct: 0, chord: 1, line: '0 0 0 0 0 0 0 0 0 0 0 0 0 0 7 7' },
    a: { play: 'arp', oct: 2, chord: 1, line: '0 2 4 7 4 2 4 7 0 2 4 9 7 4 2 4' }, p: { play: 'pad', chord: 1 },
    l: { play: 'super', oct: 2, line: '7 - - - - - 6 - 4 - - - - - . . | 5 - - - - - 4 - 2 - - - 4 - - - | 6 - - - - - 4 - 2 - - - - - . . | 3 - - - 4 - - - 1 - - - - - - .' },
    m: { play: 'super', oct: 2, line: '4 . 4 . 7 - 6 . 4 - - - 2 . 4 . | 5 . 5 . 7 - 5 . 4 - - - - - . . | 6 . 6 . 9 - 7 . 6 - 4 - 2 - 4 - | 8 - 7 - 6 - 4 - 3 - - - - - - .' } },
  // Chinese: guzheng and bamboo flute, five notes
  jade: { bpm: 84, root: 50, scale: [0, 2, 4, 7, 9], chords: [0, 3, 4, 2], gain: 1.15,
    form: ['gw', 'gwd', 'gwdf', 'gwdf', 'gpw', 'cdwp', 'cdwpf', 'gdwf'],
    g: { play: 'zheng', oct: 1, line: '0 . 2 3 5 - 3 2 3 - - . 5 6 5 3 | 2 - . 3 2 1 0 - 1 . 2 3 2 - - . | 5 - 7 . 6 5 3 - 5 . 6 5 3 2 3 - | 1 . 2 . 3 2 1 0 0 - - - . . . .' },
    c: { play: 'zheng', oct: 1, line: '5 6 8 6 5 3 5 6 8 - 10 8 6 5 3 5 | 3 5 6 5 3 2 3 5 6 - 5 3 2 - - . | 0 2 3 5 6 5 3 2 5 - 8 6 5 3 2 3 | 1 2 3 2 1 0 1 2 0 - - - . . . .' },
    f: { play: 'flute', oct: 2, line: '5 - - - - - 6 5 3 - - - - - . . | 2 - - - 3 - 5 - 3 - - - - - - . | 6 - - - 8 - - 6 5 - - - 3 - - - | 2 - 3 - 2 - 1 - 0 - - - - - - .' },
    w: { play: 'glide', chord: 1 }, d: { play: 'taiko', line: 'D . . . . . d . . . D . . . d d' }, p: { play: 'pad', chord: 1 } },
  // desert western: gallop, twang guitar and a whistle
  canyon: { bpm: 112, root: 45, scale: [0, 2, 3, 5, 7, 8, 11], chords: [0, 0, 5, 4], gain: 1.05,
    form: ['go', 'got', 'gotb', 'gobw', 'gobw', 'gbt', 'gobtr', 'gobwr'],
    g: { play: 'gallop', line: 'k . c c k . c c k . c c s . c c' }, o: { play: 'strum', chord: 1, line: 'x . . . x . x . x . . . x . x x' },
    b: { play: 'round', oct: -1, chord: 1, line: '0 . . . 4 . . . 0 . . . 4 . 2 .' },
    t: { play: 'twang', oct: 0, line: '7 - 7 8 7 - 4 - - - . . 2 3 4 . | 7 - 7 8 9 - 7 - - - . . 4 . 6 . | 5 - 5 7 5 - 3 - 2 - . . 3 2 0 . | 4 - 4 6 4 - 3 - 2 - 1 - 0 - - -' },
    w: { play: 'whistle', oct: 1, line: '4 - - - - - 7 - - - 6 - 7 - - - | 9 - - - - - 8 7 6 - - - - - . . | 5 - - - 7 - 5 - 4 - 3 - 2 - - - | 4 - - - 3 - 1 - 0 - - - - - - .' },
    r: { play: 'horn', oct: 0, line: '0 - - - - - - - 4 - - - - - - - | 4 - - - - - 3 - 2 - - - - - - - | 5 - - - - - - - 3 - - - - - - - | 4 - - - 6 - - - 7 - - - - - - -' } },
  // ice: music box, bells and a slow pulse
  frost: { bpm: 78, root: 47, scale: [0, 2, 3, 5, 7, 8, 10], chords: [0, 5, 2, 4], gain: 1.15,
    form: ['xp', 'xpe', 'xpeu', 'xpeuj', 'pvu', 'xpvu', 'xpeuj', 'xpevuj'],
    x: { play: 'box', oct: 2, chord: 1, line: '0 . 4 . 2 . 4 . 7 . 4 . 2 . 4 .' }, p: { play: 'ice', chord: 1 },
    e: { play: 'bell', oct: 2, line: '7 - - - - - - - 6 - 4 - - - - - | 5 - - - - - 4 - 3 - - - - - - - | 4 - - - - - 6 - 7 - - - 9 - - - | 8 - - - 6 - - - 4 - - - - - - -' },
    v: { play: 'choir', oct: 1, line: '4 - - - - - - - 7 - - - - - - - | 5 - - - - - - - 3 - - - 4 - - - | 6 - - - - - - - 4 - - - - - - - | 4 - - - - - - - 6 - - - - - - .' },
    u: { play: 'heart', line: 'k . . . . . k . . . . . s . . .' }, j: { play: 'sleigh', line: 'x . x . x . x . x . x . x . x x' } },
  // old Babylon: oud, hand drums and a reed flute in the hijaz scale
  babel: { bpm: 94, root: 50, scale: [0, 1, 4, 5, 7, 8, 10], chords: [0, 0, 3, 1], gain: 1.1,
    form: ['q', 'oq', 'oqb', 'oqbn', 'oqbn', 'vqb', 'vqbz', 'oqbvn'],
    q: { play: 'darbuka', line: 'D . T . t T D . t D . t T . t t' }, b: { play: 'round', oct: -2, chord: 1, line: '0 . . . . . 0 . . 0 . . 4 . . .' },
    o: { play: 'oud', oct: 0, line: '0 . 0 1 2 . 1 0 1 . 2 3 2 - . . | 4 . 3 2 3 . 2 1 2 1 0 . 1 - . . | 4 . 4 5 4 . 3 2 3 . 4 3 2 - . . | 1 . 2 1 0 . -1 0 0 - - . 0 . 0 .' },
    z: { play: 'oud', oct: 1, line: '4 5 4 3 2 3 4 . 5 4 3 2 3 - . . | 6 5 4 5 4 3 2 . 3 2 1 2 1 - . . | 3 4 5 4 3 2 3 . 4 3 2 1 2 - . . | 1 2 3 2 1 0 1 . 0 - - - . . . .' },
    n: { play: 'ney', oct: 1, line: '4 - - - - - 5 4 3 - - - 2 - - - | 3 - - - 2 - 1 - 2 - - - - - - . | 7 - - - - - 6 5 4 - - - 5 - 4 - | 3 - 2 - 1 - 2 1 0 - - - - - - .' },
    v: { play: 'choir', oct: 0, line: '0 - - - - - - - 0 - - - - - - - | 4 - - - - - - - 3 - - - 2 - - - | 3 - - - - - - - 4 - - - - - - - | 1 - - - - - - - 0 - - - - - - .' } },
  // Japan: koto and shakuhachi
  sakura: { bpm: 88, root: 52, scale: [0, 1, 5, 7, 8], chords: [0, 2, 3, 1], gain: 1.15,
    form: ['ka', 'ka', 'kad', 'kadh', 'kadh', 'mdp', 'mdph', 'kadph'],
    k: { play: 'koto', oct: 1, line: '3 - 3 - 4 - - . 3 - 3 - 4 - - . | 3 . 4 . 5 . 4 . 3 4 3 - 2 - - . | 1 . 3 . 4 . 3 1 0 - 1 - 0 - - . | 3 . 4 . 5 . 4 . 3 4 3 2 0 - - .' },
    m: { play: 'koto', oct: 1, line: '5 4 3 4 5 - 8 - 7 5 4 5 3 - - . | 4 3 2 3 4 - 5 - 4 3 1 3 0 - - . | 5 6 8 6 5 - 4 - 5 4 3 4 5 - - . | 3 4 3 1 0 1 3 4 3 1 0 - - - . .' },
    a: { play: 'kotolow', oct: 0, chord: 1, line: '0 . . 2 . . 4 . 5 . 4 . 2 . . .' },
    h: { play: 'shaku', oct: 1, line: '3 - - - - - - - 4 - 3 - - - - . | 5 - - - - - 4 - 3 - - - - - - . | 4 - - - 3 - 1 - 0 - - - - - - . | 3 - - - - - 4 3 1 - 0 - - - - .' },
    d: { play: 'taiko', line: 'D . . d . . D . . . d . D . d d' }, p: { play: 'pad', chord: 1 } },
};
for (const s of Object.values(SONGS)) for (const v of Object.values(s)) if (v && v.line) v.line = P(v.line);

export class Band {
  constructor(ctx, out) {
    this.C = ctx; this.out = ctx.createGain(); this.out.connect(out); this.cache = new Map();
    const n = ctx.sampleRate * 2, b = this.noise = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1;
    const ir = ctx.createBuffer(2, ctx.sampleRate * 2.6, ctx.sampleRate); for (let c = 0; c < 2; c++) { const x = ir.getChannelData(c); let l = 0; for (let i = 0; i < x.length; i++) { const k = i / x.length; l += (Math.random() * 2 - 1 - l) * (0.75 - 0.5 * k); x[i] = l * Math.pow(1 - k, 2.8); } }
    this.room = ctx.createConvolver(); this.room.buffer = ir; const w = ctx.createGain(); w.gain.value = 0.75; this.room.connect(w).connect(this.out);
    this.duck = ctx.createGain(); this.duck.connect(this.out); this.duckRoom = ctx.createGain(); this.duck.connect(this.duckRoom); this.duckRoom.gain.value = 0.35; this.duckRoom.connect(this.room);
  }
  song(id) { this.s = SONGS[id]; this.out.gain.value = this.s.gain * 0.8; this.i = 0; }
  get len() { return 60 / this.s.bpm / 4; }
  f(d, o = 0) { const s = this.s, n = s.scale.length, q = Math.floor(d / n); return midi(s.root + s.scale[((d % n) + n) % n] + 12 * (q + o)); }
  /** Play the 16th note number this.i at the time t. */
  step(t) {
    const s = this.s, bar = Math.floor(this.i / 16), k = this.i % 16, c = s.chords[bar % 4], on = s.form[Math.floor(bar / 4) % s.form.length], L = this.len;
    for (const key of on) {
      const p = s[key]; if (!p.line) { if (k === 0) this[p.play](t, L * 16, [c, c + 2, c + 4], p); continue; }
      const N = p.line.length, a = p.line[this.i % N]; if (a === '.' || a === '-') continue;
      const x = +a; if (Number.isNaN(x)) { this[p.play](t, a, L, c); continue; }
      let m = 1; while (m < 16 && p.line[(this.i + m) % N] === '-') m++;
      this[p.play](t, this.f(x + (p.chord ? c : 0), p.oct || 0), L * m, x);
    }
    this.i++;
  }
  // ---------------------------------------------------------------- building blocks
  env(t, a, v, d, to) { const g = this.C.createGain(); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(v, t + a); g.gain.setValueAtTime(v, t + Math.max(a, d - 0.05)); g.gain.linearRampToValueAtTime(0, t + d + 0.05); g.connect(to || this.out); return g; }
  hit(t, v, d, to) { const g = this.C.createGain(); g.gain.setValueAtTime(v, t); g.gain.exponentialRampToValueAtTime(0.0005, t + d); g.connect(to || this.out); return g; }
  osc(t, type, f, d, to, det = 0) { const o = this.C.createOscillator(); o.type = type; o.frequency.setValueAtTime(f, t); o.detune.value = det; o.connect(to); o.start(t); o.stop(t + d + 0.1); return o; }
  lp(f, q = 0.7, type = 'lowpass') { const b = this.C.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; return b; }
  hiss(t, type, f, q, v, d, to) { const n = this.C.createBufferSource(); n.buffer = this.noise; const b = this.lp(f, q, type); n.connect(b).connect(this.hit(t, v, d, to)); n.start(t, Math.random() * 1.5); n.stop(t + d + 0.05); return b; }
  /** A plucked string (Karplus-Strong). bright 0..1, decay in seconds, pick = place of the finger. */
  string(f, bright, decay, pick) {
    const key = [Math.round(f * 10), bright, decay, pick].join(); let b = this.cache.get(key); if (b) return b;
    const R = this.C.sampleRate, n = Math.round(R * Math.min(3, decay * 1.4)), N = R / f - 0.5, M = Math.floor(N), fr = N - M; b = this.C.createBuffer(1, n, R); const y = b.getChannelData(0), x = new Float32Array(M + 2); let l = 0;
    for (let i = 0; i < x.length; i++) { l += (Math.random() * 2 - 1 - l) * bright; x[i] = l; } const pk = Math.max(1, Math.floor(M * pick)); const e = x.map((v, i) => v - x[(i + pk) % x.length]);
    const g = Math.pow(0.001, 1 / (f * decay)); let p = 0; for (let i = 0; i < n; i++) { let v; if (i < M + 2) v = e[i]; else { const a = y[i - M] * (1 - fr) + y[i - M - 1] * fr; v = g * (a * 0.5 + p * 0.5); p = a; } y[i] = v; }
    let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(y[i])); for (let i = 0; i < n; i++) y[i] *= Math.min(1, (n - i) / 2000) / m; this.cache.set(key, b); return b;
  }
  pluck(t, f, v, bright, decay, pick, wet = 0.3, bend = 0) {
    const s = this.C.createBufferSource(), g = this.C.createGain(); s.buffer = this.string(f, bright, decay, pick); g.gain.value = v; s.connect(g); g.connect(this.out);
    const w = this.C.createGain(); w.gain.value = wet; g.connect(w).connect(this.room); if (bend) { s.playbackRate.setValueAtTime(Math.pow(2, -bend / 12), t); s.playbackRate.linearRampToValueAtTime(1, t + 0.09); } s.start(t); return s;
  }
  blow(t, f, d, v, breath, type, vib, slide = 0.06) {
    const g = this.C.createGain(), a = Math.min(0.09, d * 0.3); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(v, t + a); g.gain.linearRampToValueAtTime(v * 0.8, t + d * 0.7); g.gain.linearRampToValueAtTime(0, t + d + 0.07); g.connect(this.out); g.connect(this.room);
    const o = this.osc(t, type, f, d, g), o2 = this.C.createGain(); o2.gain.value = 0.22; o2.connect(g); const h = this.osc(t, 'sine', f * 2, d, o2); for (const q of [o, h]) { q.detune.setValueAtTime(-90 * slide * 16, t); q.detune.linearRampToValueAtTime(0, t + slide); }
    const l = this.C.createOscillator(), lg = this.C.createGain(); l.frequency.value = 5.3; lg.gain.setValueAtTime(0, t); lg.gain.linearRampToValueAtTime(vib, t + Math.min(0.5, d)); l.connect(lg); lg.connect(o.detune); lg.connect(h.detune); l.start(t); l.stop(t + d + 0.1);
    const n = this.C.createBufferSource(), nf = this.lp(f * 2, 3, 'bandpass'), ng = this.C.createGain(); n.buffer = this.noise; n.loop = true; ng.gain.value = breath; n.connect(nf).connect(ng).connect(g); n.start(t, Math.random()); n.stop(t + d + 0.1);
  }
  saws(t, F, d, v, cut, to, a = 0.01, spread = 9) { const g = this.env(t, a, v, d, to), l = this.lp(cut, 0.8); l.connect(g); for (const f of F) for (const k of [-spread, spread]) this.osc(t, 'sawtooth', f, d, l, k); return [l, g]; }
  // ---------------------------------------------------------------- instruments
  zheng(t, f, d) { this.pluck(t, f, 0.36, 0.75, 1.9, 0.12, 0.4, d > this.len * 1.5 ? 1.2 : 0); this.pluck(t + 0.004, f * 2, 0.07, 0.8, 0.9, 0.1, 0.3); }
  glide(t, D, C) { if (Math.floor(this.i / 16) % 2) return; for (let i = 0; i < 11; i++) this.pluck(t + i * 0.055, this.f(C[0] + i, 0), 0.05 + i * 0.008, 0.6, 1.6, 0.14, 0.6); }
  koto(t, f, d) { this.pluck(t, f, 0.38, 0.6, 1.2, 0.08, 0.4, d > this.len * 1.8 ? 0.7 : 0); }
  kotolow(t, f) { this.pluck(t, f, 0.2, 0.42, 1.6, 0.2, 0.35); }
  oud(t, f, d) { this.pluck(t, f, 0.42, 0.34, 0.85, 0.22, 0.25); this.pluck(t + 0.009, f * 1.003, 0.26, 0.3, 0.8, 0.27, 0.2); if (d > this.len * 1.8) for (let i = 1; i < 5; i++) this.pluck(t + i * this.len / 2, f, 0.17, 0.32, 0.5, 0.22, 0.2); }
  twang(t, f, d) { this.pluck(t, f, 0.46, 0.55, 2.2, 0.09, 0.5, 0.5); this.pluck(t + 0.17, f, 0.13, 0.5, 1.2, 0.09, 0.5); }
  strum(t, a, L, c) { [0, 2, 4, 7].forEach((d, i) => this.pluck(t + i * 0.011, this.f(c + d, 0), 0.085, 0.5, 0.42, 0.16, 0.1)); }
  flute(t, f, d) { this.blow(t, f, d, 0.15, 0.22, 'sine', 16); }
  ney(t, f, d) { this.blow(t, f, d, 0.17, 0.6, 'triangle', 20, 0.1); }
  shaku(t, f, d) { this.blow(t, f, d, 0.18, 0.75, 'sine', 26, 0.14); }
  whistle(t, f, d) { this.blow(t, f * 2, d, 0.11, 0.1, 'sine', 24, 0.08); }
  horn(t, f, d) { const [l, g] = this.saws(t, [f, f * 1.5], d, 0.05, 500, this.out, 0.12, 6); l.frequency.linearRampToValueAtTime(1300, t + d * 0.6); g.connect(this.room); }
  pad(t, D, C) { this.saws(t, C.map((c) => this.f(c, 1)), D, 0.024, 850, this.duck, D * 0.25, 11); }
  ice(t, D, C) { for (const c of C) { const g = this.env(t, D * 0.35, 0.05, D, this.out); g.connect(this.room); this.osc(t, 'triangle', this.f(c, 1), D, g, -6); this.osc(t, 'sine', this.f(c, 2), D, g, 7); } const s = this.env(t, 0.3, 0.12, D, this.out); this.osc(t, 'sine', this.f(C[0], -1), D, s); }
  choir(t, f, d) { const g = this.env(t, 0.22, 0.15, d, this.out); g.connect(this.room); for (const [q, v] of [[620, 1], [1080, 0.5], [2500, 0.16]]) { const b = this.lp(q, 5, 'bandpass'), a = this.C.createGain(); a.gain.value = v; b.connect(a).connect(g); for (const k of [-13, 0, 12]) this.osc(t, 'sawtooth', f, d, b, k); } }
  bell(t, f, d) { const D = Math.max(1.4, d * 1.3), g = this.hit(t, 0.15, D); g.connect(this.room); this.osc(t, 'sine', f, D, g); const h = this.hit(t, 0.06, D * 0.5); this.osc(t, 'sine', f * 2.76, D * 0.5, h); const k = this.hit(t, 0.025, D * 0.25); this.osc(t, 'sine', f * 5.4, D * 0.25, k); }
  box(t, f) { const g = this.hit(t, 0.085, 0.75); g.connect(this.room); this.osc(t, 'sine', f, 0.75, g); const h = this.hit(t, 0.03, 0.22); this.osc(t, 'sine', f * 4.02, 0.22, h); }
  arp(t, f) { const g = this.hit(t, 0.075, 0.22, this.duck), l = this.lp(1500 + 1100 * Math.sin(this.i / 41), 4); l.connect(g); this.osc(t, 'sawtooth', f, 0.22, l, 5); this.osc(t, 'square', f, 0.22, l, -5); }
  synthbass(t, f) { const g = this.hit(t, 0.3, 0.17), l = this.lp(900, 6); l.frequency.setValueAtTime(1100, t); l.frequency.exponentialRampToValueAtTime(170, t + 0.14); l.connect(g); this.osc(t, 'sawtooth', f, 0.17, l); this.osc(t, 'square', f, 0.17, l, 7); }
  super(t, f, d) { const g = this.env(t, 0.02, 0.062, d, this.out); g.connect(this.room); const l = this.lp(2600, 1); l.connect(g); for (const k of [-14, -5, 5, 14]) { const o = this.osc(t, 'sawtooth', f, d, l, k); o.frequency.setValueAtTime(f * 0.94, t); o.frequency.exponentialRampToValueAtTime(f, t + 0.05); } }
  square(t, f, d) { const D = Math.max(0.11, d * 0.85), g = this.env(t, 0.006, 0.06, D, this.out), l = this.lp(2300, 2); g.connect(this.duckRoom); l.connect(g); this.osc(t, 'square', f, D, l, -6); this.osc(t, 'sawtooth', f, D, l, 6); }
  brass(t, a, L, c) { const [l] = this.saws(t, [0, 2, 4, 6].map((d) => this.f(c + d, 1)), 0.15, 0.05, 700, this.out, 0.008, 8); l.frequency.setValueAtTime(700, t); l.frequency.linearRampToValueAtTime(3200, t + 0.04); l.frequency.linearRampToValueAtTime(900, t + 0.16); }
  funk(t, f, d, x) { const g = this.hit(t, 0.36, x >= 7 ? 0.13 : 0.24), l = this.lp(900, 7); l.frequency.setValueAtTime(x >= 7 ? 2600 : 1300, t); l.frequency.exponentialRampToValueAtTime(190, t + 0.16); l.connect(g); this.osc(t, 'sawtooth', f, 0.25, l); this.osc(t, 'sine', f, 0.25, g); }
  round(t, f, d) { const g = this.hit(t, 0.4, 0.42); this.osc(t, 'triangle', f, 0.42, g); const h = this.hit(t, 0.1, 0.06); this.osc(t, 'sawtooth', f * 2, 0.06, h); }
  // ---------------------------------------------------------------- drums
  boom(t, f0, f1, v, d, wet) { const g = this.hit(t, v, d); if (wet) g.connect(this.room); const o = this.osc(t, 'sine', f0, d, g); o.frequency.exponentialRampToValueAtTime(f1, t + d * 0.35); }
  pump(t, k = 0.35) { const g = this.duck.gain; g.setValueAtTime(k, t); g.linearRampToValueAtTime(1, t + 0.24); }
  kick(t) { this.boom(t, 150, 46, 0.75, 0.3); this.hiss(t, 'highpass', 3000, 0.5, 0.07, 0.02); this.pump(t); }
  house(t, a) { if (a === 'c') { for (const k of [0, 0.011, 0.022]) this.hiss(t + k, 'bandpass', 1500, 1.2, 0.3, 0.13); this.hiss(t, 'bandpass', 1800, 0.8, 0.12, 0.3, this.room); } else this.hiss(t, 'highpass', 8000, 0.7, a === 'o' ? 0.13 : 0.06, a === 'o' ? 0.13 : 0.04); }
  retro(t, a) { if (a === 'k') { this.boom(t, 140, 44, 0.8, 0.34); this.pump(t, 0.45); } else if (a === 's') { this.hiss(t, 'bandpass', 1700, 0.6, 0.5, 0.19); this.boom(t, 230, 160, 0.3, 0.13); this.hiss(t, 'bandpass', 1500, 0.5, 0.35, 0.2, this.room); } else this.hiss(t, 'highpass', 8500, 0.7, 0.07, 0.045); }
  taiko(t, a) { const b = a === 'D'; this.boom(t, b ? 105 : 170, b ? 52 : 96, b ? 0.6 : 0.24, b ? 0.75 : 0.3, 1); this.hiss(t, 'lowpass', 900, 0.6, b ? 0.2 : 0.09, 0.07); }
  gallop(t, a) { if (a === 'k') this.boom(t, 125, 50, 0.62, 0.24); else if (a === 's') { this.hiss(t, 'bandpass', 2100, 0.7, 0.36, 0.15); this.boom(t, 210, 150, 0.22, 0.12, 1); } else { this.hiss(t, 'bandpass', 1150, 9, 0.42, 0.045); this.hiss(t, 'highpass', 6500, 0.7, 0.03, 0.03); } }
  darbuka(t, a) { if (a === 'D') this.boom(t, 135, 72, 0.7, 0.33, 1); else { const s = a === 'T'; this.hiss(t, 'bandpass', s ? 3300 : 2500, 2.4, s ? 0.5 : 0.2, s ? 0.075 : 0.045); this.boom(t, s ? 520 : 430, s ? 400 : 360, s ? 0.13 : 0.05, 0.08); } }
  heart(t, a) { if (a === 'k') this.boom(t, 92, 44, 0.5, 0.4); else { this.hiss(t, 'bandpass', 1300, 0.6, 0.13, 0.35, this.room); this.hiss(t, 'highpass', 5000, 0.6, 0.05, 0.09); } }
  sleigh(t) { this.hiss(t, 'bandpass', 7400, 5, 0.11, 0.09); this.hiss(t, 'bandpass', 9800, 7, 0.07, 0.07); }
}
