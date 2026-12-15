/*
 BRANCHES (Fractal Forest) - browser port of fractal_forest/ff_core.py (TouchDesigner version).
 Voice draws, silent movement erases. Same math, same parameters; no TouchDesigner dependency.

 Units: the visible viewport is A = 16/9 wide and 1 high, y up, ground at P.ground.
 The world is `worldwidth` viewports wide; plants live in world x. Viewport left edge = vx.
 Camera frames arrive already mirrored, as Float32Array (H x W x 3), rows bottom -> top.
*/
(function (root) {
'use strict';
const A = 16 / 9;
const K_SUB = 3;
const MAXSEG = 512 * 256;
const VW = 128, VH = 72;
const PI = Math.PI;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;
function smoothstep(a, b, x) { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
const ease = (dt, tau) => (tau <= 1e-6 ? 1 : 1 - Math.exp(-dt / tau));

function median(arr) {
  const a = Float64Array.from(arr).sort(); const n = a.length;
  if (!n) return 0;
  return n % 2 ? a[(n - 1) / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}
function percentile(arr, q) {            // numpy default (linear interpolation)
  const a = Float64Array.from(arr).sort(); const n = a.length;
  if (!n) return 0;
  const pos = (n - 1) * q / 100, i = Math.floor(pos), f = pos - i;
  return i + 1 < n ? a[i] + (a[i + 1] - a[i]) * f : a[i];
}

// seeded RNG (mulberry32) with Box-Muller normals
class RNG {
  constructor(seed) { this.s = (seed >>> 0) || 1; this.spare = null; }
  random() {
    let t = (this.s = (this.s + 0x6D2B79F5) | 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  normal(mu, sd) {
    if (!sd) return mu;
    let z;
    if (this.spare !== null) { z = this.spare; this.spare = null; }
    else {
      let u = 0, v = 0;
      while (u <= 1e-12) u = this.random();
      v = this.random();
      const r = Math.sqrt(-2 * Math.log(u));
      z = r * Math.cos(2 * PI * v); this.spare = r * Math.sin(2 * PI * v);
    }
    return mu + sd * z;
  }
}

// =========================================================================== AUDIO
/* YIN (de Cheveigne & Kawahara 2002): d(tau) = sum_j (x_j - x_{j+tau})^2 over W = n/2 samples,
   d'(tau) = d(tau) tau / sum_{k<=tau} d(k); first dip under thresh (then its local minimum) is the
   period, refined by a parabola. Confidence = 1 - d'(tau). */
function yin(x, sr, fmin, fmax, thresh) {
  const n = x.length; let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  const W = n >> 1;
  const tmin = Math.max(2, Math.floor(sr / fmax));
  const tmax = Math.min(W - 2, Math.ceil(sr / fmin) + 1);
  if (tmax <= tmin + 2) return [0, 0, false];
  const xs = new Float64Array(n);
  for (let i = 0; i < n; i++) xs[i] = x[i] - mean;
  const cm = new Float64Array(tmax + 2);
  cm[0] = 1; let run = 0;
  for (let tau = 1; tau < tmax + 2; tau++) {
    let d = 0;
    for (let j = 0; j < W; j++) { const e = xs[j] - xs[j + tau]; d += e * e; }
    run += d;
    cm[tau] = d * tau / Math.max(run, 1e-12);
  }
  let t = -1;
  for (let k = tmin; k < tmax; k++) if (cm[k] < thresh) { t = k; break; }
  if (t >= 0) { while (t + 1 < tmax && cm[t + 1] < cm[t]) t++; }
  else { t = tmin; for (let k = tmin; k < tmax; k++) if (cm[k] < cm[t]) t = k; }
  const a = cm[t - 1], b = cm[t], c = cm[t + 1];
  const den = a - 2 * b + c;
  const off = Math.abs(den) > 1e-12 ? 0.5 * (a - c) / den : 0;
  const tau = t + clamp(off, -0.5, 0.5);
  return [sr / tau, clamp(1 - cm[t], 0, 1), true];
}

class Audio {
  constructor(sr) {
    this.sr = sr || 48000;
    this.BLOCK = 2048;
    this.buf = new Float32Array(8192);
    this.phase = 0;
    this.noise = new RNG(5);
    this.reset();
  }
  reset() {
    this.f0 = 0; this.conf = 0; this.semi = null; this.oct_t = 0; this.pnorm = 0.5;
    this.rms_db = -90; this.loud = 0; this.active = false; this.on_t = 0; this.off_t = 0; this.voiced = false;
    this.env = -90; this.nf = -60; this.hist = []; this.t = 0; this.silent_t = 99; this.g_on = 0; this.g_off = 0;
  }
  push(s) {
    const n = s.length, B = this.buf;
    if (!n) return;
    if (n >= B.length) { B.set(s.subarray(n - B.length)); return; }
    B.copyWithin(0, n); B.set(s, B.length - n);
  }
  synth(dt, freq, level) {        // harmonic test voice: 10 partials with 1/k amplitudes + a little noise
    const n = Math.max(1, Math.round(this.sr * dt));
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let v = 0;
      if (level > 0 && freq > 0) {
        const t = (this.phase + i) / this.sr;
        for (let k = 1; k <= 10; k++) v += Math.sin(2 * PI * freq * k * t) / k;
        v *= level * 0.25 / 1.9;
      }
      y[i] = v + 0.0005 * this.noise.normal(0, 1);
    }
    this.phase += n;
    return y;
  }
  update(dt, P) {
    const B = this.buf, n0 = B.length - this.BLOCK, ms = P.micsensitivity;
    const x = new Float64Array(this.BLOCK);
    for (let i = 0; i < this.BLOCK; i++) x[i] = B[n0 + i] * ms;
    let e = 0;
    for (let i = this.BLOCK - 1024; i < this.BLOCK; i++) e += x[i] * x[i];
    const rms = Math.sqrt(e / 1024 + 1e-12);
    this.rms_db = 20 * Math.log10(rms + 1e-9);
    this.t += dt;
    const a = this.rms_db > this.env ? ease(dt, 0.015) : ease(dt, 0.12);
    this.env += (this.rms_db - this.env) * a;
    if (!this.active) {
      if (this.env < this.nf + 6) this.nf += (this.env - this.nf) * ease(dt, 3.0);
      else this.nf += (this.env - this.nf) * ease(dt, 60.0);
    }
    let g_on, g_off, l_floor;
    if (P.autogate) { g_on = this.nf + P.gatemargin; g_off = g_on - P.gatehyst; l_floor = this.nf + P.loudoffset; }
    else { g_on = P.gateon; g_off = P.gateoff; l_floor = P.gateoff; }
    this.g_on = g_on; this.g_off = g_off;
    if (!this.active) {
      this.on_t = this.env > g_on ? this.on_t + dt : 0;
      if (this.on_t >= P.attack) { this.active = true; this.off_t = 0; }
    } else {
      this.off_t = this.env < g_off ? this.off_t + dt : 0;
      if (this.off_t >= P.release) { this.active = false; this.on_t = 0; }
    }
    this.silent_t = this.active ? 0 : this.silent_t + dt;
    const target = this.active ? clamp((this.env - l_floor) / Math.max(P.loudrange, 1), 0, 1) : 0;
    this.loud += (target - this.loud) * ease(dt, P.loudsmooth);
    this.voiced = false;
    const lo = P.pitchlow, hi = Math.max(P.pitchhigh, lo * 1.1);
    if (this.env > g_off) {
      const xd = new Float64Array(this.BLOCK / 2);
      for (let i = 0; i < xd.length; i++) xd[i] = 0.5 * (x[2 * i] + x[2 * i + 1]);
      const [f, conf, ok] = yin(xd, this.sr / 2, P.pitchmin, P.pitchmax, 0.2);
      if (ok && conf >= P.pitchconf && f >= P.pitchmin && f <= P.pitchmax) {
        let s = 12 * Math.log2(f / P.pitchmin);
        if (this.semi !== null) {
          const jump = s - this.semi;
          if (Math.abs(Math.abs(jump) - 12) < 1.5) {          // octave guard
            this.oct_t += dt;
            if (this.oct_t < P.octavehold) s = this.semi;
            else { this.semi = s; this.oct_t = 0; }
          } else this.oct_t = 0;
        }
        this.voiced = true; this.conf = conf;
        this.semi = this.semi === null ? s : this.semi + (s - this.semi) * ease(dt, P.pitchsmooth);
        this.f0 = P.pitchmin * Math.pow(2, this.semi / 12);
        this.pnorm = clamp(Math.log2(this.f0 / lo) / Math.log2(hi / lo), 0, 1);
        this.hist.push([this.t, this.pnorm]);
      }
    }
    if (!this.voiced) this.conf *= 0.9;
    while (this.hist.length && this.t - this.hist[0][0] > P.pitchwindow) this.hist.shift();
  }
  stable_pitch() { return this.hist.length ? median(this.hist.map(h => h[1])) : this.pnorm; }
}

// =========================================================================== VISION
function lumgrad(L, w, h) {
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let r = 0; r < h; r++) for (let c = 1; c < w - 1; c++) gx[r * w + c] = L[r * w + c + 1] - L[r * w + c - 1];
  for (let r = 1; r < h - 1; r++) for (let c = 0; c < w; c++) gy[r * w + c] = L[(r + 1) * w + c] - L[(r - 1) * w + c];
  return [gx, gy];
}
function lum(c, N) { const L = new Float32Array(N); for (let i = 0; i < N; i++) L[i] = (c[3 * i] + c[3 * i + 1] + c[3 * i + 2]) / 3; return L; }
function dilate(m, w, h, r) {
  let out = Uint8Array.from(m);
  for (let k = 0; k < r; k++) {
    const o = Uint8Array.from(out);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (out[i]) continue;
      if ((y > 0 && out[i - w]) || (y < h - 1 && out[i + w]) || (x > 0 && out[i - 1]) || (x < w - 1 && out[i + 1])) o[i] = 1;
    }
    out = o;
  }
  return out;
}
/* Fill every column between its lowest and highest body pixel (a standing body is convex along columns). */
function spanFill(m, w, h) {
  const o = new Uint8Array(w * h);
  for (let x = 0; x < w; x++) {
    let lo = -1, hi = -1;
    for (let y = 0; y < h; y++) if (m[y * w + x]) { if (lo < 0) lo = y; hi = y; }
    if (lo >= 0) for (let y = lo; y <= hi; y++) o[y * w + x] = 1;
  }
  return o;
}
/* Keep the largest group of occupied columns (gaps of more than `gap` empty columns split groups). */
function mainBody(m, w, h, gap = 4) {
  const cols = new Float64Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) cols[x] += m[y * w + x];
  const runs = []; let s = -1, prev = -1;
  for (let x = 0; x < w; x++) {
    if (!cols[x]) continue;
    if (s < 0) { s = x; prev = x; continue; }
    if (x - prev > gap + 1) { runs.push([s, prev]); s = x; }
    prev = x;
  }
  if (s < 0) return m;
  runs.push([s, prev]);
  if (runs.length === 1) return m;
  let best = runs[0], bs = -1;
  for (const r of runs) { let t = 0; for (let x = r[0]; x <= r[1]; x++) t += cols[x]; if (t > bs) { bs = t; best = r; } }
  const o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = best[0]; x <= best[1]; x++) o[y * w + x] = m[y * w + x];
  return o;
}

/* Silhouette pipeline (v3): median background + per-pixel noise statistics (median / 1.4826 MAD),
   per-channel exposure gain, shift-tolerant colour + new-edge texture score, per-pixel threshold,
   3x3 majority, hysteresis, main body, span fill; then presence, position, distance-invariant crouch,
   regression velocity, in-place motion and the body profile used for erasure. */
class Vision {
  constructor() { this.w = VW; this.h = VH; this.N = VW * VH; this.bg = null; this.prev = null; this.calframes = 40; this.reset(); }
  reset() {
    Object.assign(this, {
      present: false, raw_present: false, pres_t: 0, lost_t: 0, x: 0.5, foot_x: 0.5, x0: 0.5, x1: 0.5,
      foot_v: 0, top_v: 0, height: 0, width: 0, ratio: 0, stand_h: null, rel_h: 1, crouch: 0, clipped: false,
      vx: 0, motion: 0, speed: 0, mass: 0, cols_u: new Float64Array(0), cols_top: new Float64Array(0),
      mask: null, raw: null, prob: null, noise: 0, empty_t: 0, r_hist: [], stand_buf: [], stand_t: 0, xs: [], t: 0,
      cal_n: 0, still_t: 0,
    });
  }
  calibrate() {
    this.bg = null; this.prob = null; this.cal_n = 0; this.mask = this.raw = this.prev = null;
    this.r_hist = []; this.stand_buf = []; this.stand_h = null; this.ratio = 0; this.crouch = 0;
  }
  get calibrating() { return !this.synth && (this.bg === null || this.cal_n < 2 * this.calframes); }
  get calProgress() { return this.bg === null ? 0 : Math.min(1, this.cal_n / (2 * this.calframes)); }

  score(c, P) {
    const { w, h, N } = this, bg = this.bg, r = P.shifttol | 0;
    const diff = new Float32Array(N).fill(1e9);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      for (let y = 0; y < h; y++) {
        const yy = clamp(y + dy, 0, h - 1);
        for (let x = 0; x < w; x++) {
          const xx = clamp(x + dx, 0, w - 1), i = 3 * (y * w + x), j = 3 * (yy * w + xx);
          const d = (Math.abs(c[i] - bg[j]) + Math.abs(c[i + 1] - bg[j + 1]) + Math.abs(c[i + 2] - bg[j + 2])) / 3;
          if (d < diff[y * w + x]) diff[y * w + x] = d;
        }
      }
    }
    const [gx, gy] = lumgrad(lum(c, N), w, h);
    const gb = new Float32Array(N);
    for (let i = 0; i < N; i++) gb[i] = 0.5 * (Math.abs(this.bgx[i]) + Math.abs(this.bgy[i]));
    let gbm = gb;
    if (r > 0) {
      gbm = Float32Array.from(gb);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let m = gbm[y * w + x];
        for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
          const v = gb[clamp(y + dy, 0, h - 1) * w + clamp(x + dx, 0, w - 1)];
          if (v > m) m = v;
        }
        gbm[y * w + x] = m;
      }
    }
    const s = new Float32Array(N), texw = P.texw;
    for (let i = 0; i < N; i++) {
      const gc = 0.5 * (Math.abs(gx[i]) + Math.abs(gy[i]));
      s[i] = diff[i] + texw * Math.max(gc - gbm[i], 0);
    }
    return s;
  }

  update(img, dt, P) {
    const { w, h, N } = this;
    const c = img;
    this.t += dt;
    this.calframes = P.calframes | 0;
    if (this.bg === null) { this.bg = Float32Array.from(c); this.cal_n = 0; this.prob = null; this.prev = null; }
    const nc = this.calframes;
    if (this.cal_n < nc) {
      if (this.cal_n === 0) this.cal_stack = [];
      this.cal_n++;
      this.cal_stack.push(Float32Array.from(c));
      if (this.cal_n === nc) {
        const S = this.cal_stack, tmp = new Float64Array(S.length);
        for (let i = 0; i < N * 3; i++) {
          for (let k = 0; k < S.length; k++) tmp[k] = S[k][i];
          this.bg[i] = median(tmp);
        }
        [this.bgx, this.bgy] = lumgrad(lum(this.bg, N), w, h);
        this.cal_scores = [];
      }
      this._measure(new Uint8Array(N), dt, P); return;
    }
    if (this.cal_n < 2 * nc) {
      this.cal_n++;
      this.cal_scores.push(this.score(c, P));
      if (this.cal_n === 2 * nc) {
        const S = this.cal_scores, tmp = new Float64Array(S.length);
        this.smean = new Float32Array(N); this.svar = new Float32Array(N);
        let tot = 0;
        for (let i = 0; i < N; i++) {
          for (let k = 0; k < S.length; k++) tmp[k] = S[k][i];
          const m = median(tmp);
          for (let k = 0; k < S.length; k++) tmp[k] = Math.abs(S[k][i] - m);
          const mad = median(tmp) * 1.4826;
          this.smean[i] = m; this.svar[i] = mad * mad; tot += mad;
        }
        this.noise = tot / N;
        this.cal_stack = this.cal_scores = null;
      }
      this._measure(new Uint8Array(N), dt, P); return;
    }
    // 1 exposure / white balance, reference = outside the dilated last silhouette
    let ref = this.mask ? dilate(this.mask, w, h, 3) : null;
    let nref = 0;
    if (ref) for (let i = 0; i < N; i++) { ref[i] = ref[i] ? 0 : 1; nref += ref[i]; }
    if (!ref || nref < 0.2 * N) { ref = new Uint8Array(N).fill(1); nref = N; }
    const sb = [0, 0, 0], sc = [0, 0, 0];
    for (let i = 0; i < N; i++) if (ref[i]) for (let k = 0; k < 3; k++) { sb[k] += this.bg[3 * i + k]; sc[k] += c[3 * i + k]; }
    const gain = [0, 1, 2].map(k => clamp((sb[k] / nref) / Math.max(sc[k] / nref, 1e-4), 0.5, 2));
    const cc = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) cc[3 * i + k] = clamp(c[3 * i + k] * gain[k], 0, 1);
    // 2 score, 3 per-pixel threshold
    const s = this.score(cc, P);
    const raw = new Float32Array(N), nk = P.noisek;
    for (let i = 0; i < N; i++) raw[i] = s[i] > P.detectsens + this.smean[i] + nk * Math.sqrt(this.svar[i]) ? 1 : 0;
    // 4 majority, hysteresis, main body
    const box = new Float32Array(N);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let t = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) t += raw[clamp(y + dy, 0, h - 1) * w + clamp(x + dx, 0, w - 1)];
      box[y * w + x] = t / 9;
    }
    let on = new Uint8Array(N);
    if (!this.prob) { this.prob = Float32Array.from(box); for (let i = 0; i < N; i++) on[i] = box[i] > 0.5 ? 1 : 0; }
    else {
      const k = ease(dt, P.masksmooth), was = this.raw;
      for (let i = 0; i < N; i++) {
        this.prob[i] += (box[i] - this.prob[i]) * k;
        on[i] = (this.prob[i] > 0.5 || (was && was[i] && this.prob[i] > 0.3)) ? 1 : 0;
      }
    }
    let mask = P.singlebody ? mainBody(on, w, h) : on;
    this.raw = mask;
    // 5 span fill
    const filled = P.fillbody ? spanFill(mask, w, h) : mask;
    this._measure(filled, dt, P);
    // background maintenance: fast while the room is empty, slow outside the body otherwise
    if (!this.present) {
      this.empty_t += dt;
      if (this.empty_t > 1.5) {
        const k = ease(dt, 2.0), k2 = ease(dt, 4.0);
        for (let i = 0; i < N * 3; i++) this.bg[i] += (cc[i] - this.bg[i]) * k;
        for (let i = 0; i < N; i++) this.smean[i] += (s[i] - this.smean[i]) * k2;
        [this.bgx, this.bgy] = lumgrad(lum(this.bg, N), w, h);
      }
    } else {
      this.empty_t = 0;
      const keep = dilate(filled, w, h, 3), k = ease(dt, 30.0);
      for (let i = 0; i < N; i++) if (!keep[i]) for (let j = 0; j < 3; j++) this.bg[3 * i + j] += (cc[3 * i + j] - this.bg[3 * i + j]) * k;
      // self-healing: a 'body' that has not moved at all for healtime s is most likely a changed background
      this.still_t = (this.motion < 0.01 && Math.abs(this.vx) < 0.01) ? this.still_t + dt : 0;
      if (this.still_t > P.healtime) {
        const kh = ease(dt, 8.0);
        for (let i = 0; i < N * 3; i++) this.bg[i] += (cc[i] - this.bg[i]) * kh;
        [this.bgx, this.bgy] = lumgrad(lum(this.bg, N), w, h);
      }
    }
  }

  synthetic(dt, P, x, present, rel_h, motion = 0, scale = 1) {
    const { w, h } = this, mask = new Uint8Array(w * h);
    this.t += dt;
    if (present) {
      const foot = Math.round(0.06 * h + (1 - scale) * 0.12 * h);
      const head_h = Math.max(2, Math.round(0.11 * h * scale));
      const top = Math.round(foot + rel_h * 0.75 * h * scale) - head_h;
      const hw = 0.06 * scale;
      const c0 = Math.max(0, Math.floor((x - hw) * w)), c1 = Math.max(0, Math.min(w, Math.floor((x + hw) * w)));
      for (let y = foot; y < top; y++) for (let xx = c0; xx < c1; xx++) mask[y * w + xx] = 1;
      const hd = Math.max(1, Math.round(0.028 * scale * w)), hx = Math.floor(x * w);
      for (let y = top; y < Math.min(h, top + head_h); y++)
        for (let xx = Math.max(0, hx - hd); xx < Math.max(0, Math.min(w, hx + hd)); xx++) mask[y * w + xx] = 1;
    }
    this.raw = mask;
    this.synth = true;
    this._measure(mask, dt, P, true, motion);
  }

  _measure(mask, dt, P, synthetic = false, synth_motion = 0) {
    const { w, h } = this;
    this.mask = mask;
    let tot = 0;
    const cols = new Float64Array(w), rows = new Float64Array(h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { cols[x]++; rows[y]++; tot++; }
    const mass = tot / (w * h);
    this.mass = mass;
    const raw_present = P.presencemin < mass && mass <= P.presencemax;
    this.raw_present = raw_present;
    if (raw_present) { this.pres_t += dt; this.lost_t = 0; if (this.pres_t > 0.2) this.present = true; }
    else { this.lost_t += dt; this.pres_t = 0; if (this.lost_t > P.lostgrace) this.present = false; }
    if (!raw_present) {
      this.motion *= 0.8; this.vx *= 0.8; this.xs = []; this.speed = this._speed(P); this.prev = mask;
      this.cols_u = new Float64Array(0); this.cols_top = new Float64Array(0);
      return;
    }
    const u = x => (x + 0.5) / w;
    let cx = 0;
    for (let x = 0; x < w; x++) cx += cols[x] * u(x);
    cx /= tot;
    let acc = 0, x0 = u(w - 1), x1 = u(w - 1), got0 = false;
    for (let x = 0; x < w; x++) {
      acc += cols[x] / tot;
      if (!got0 && acc >= 0.04) { x0 = u(x); got0 = true; }
      if (acc >= 0.96) { x1 = u(x); break; }
    }
    const body_rows = [];
    for (let y = 0; y < h; y++) if (rows[y] > 0) body_rows.push(rows[y]);
    const thr = Math.max(2, 0.3 * median(body_rows));
    let foot_r = -1, top_r = -1;
    for (let y = 0; y < h; y++) if (rows[y] >= thr) { if (foot_r < 0) foot_r = y; top_r = y + 1; }
    if (foot_r < 0) { foot_r = 0; top_r = 0; }
    const fbh = Math.max(2, Math.floor(h / 18));
    let fs = 0, fsum = 0;
    for (let y = foot_r; y < Math.min(h, foot_r + fbh); y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { fs += u(x); fsum++; }
    const fx = fsum > 0 ? fs / fsum : cx;
    const height = Math.max(0, (top_r - foot_r) / h);
    const body = Array.from(rows.subarray(foot_r, top_r));
    const n = body.length;
    const width = n ? median(body.slice(0, Math.max(1, Math.floor(n * 0.6)))) / w : 0;
    const band = Math.max(3, Math.round(h * P.headband));
    const cj = clamp(Math.floor(cx * w), 0, w - 1);
    const runs = [];
    for (let r = Math.max(foot_r, top_r - band); r < top_r; r++) {
      const o = r * w;
      let any = false;
      for (let x = 0; x < w; x++) if (mask[o + x]) { any = true; break; }
      if (!any) continue;
      let j = cj;
      if (!mask[o + cj]) { let bd = 1e9; for (let x = 0; x < w; x++) if (mask[o + x] && Math.abs(x - cj) < bd) { bd = Math.abs(x - cj); j = x; } }
      let l = j, rr = j;
      while (l - 1 >= 0 && mask[o + l - 1]) l--;
      while (rr + 1 < w && mask[o + rr + 1]) rr++;
      runs.push(rr - l + 1);
    }
    const headw = runs.length ? percentile(runs, 30) / w : 0;
    const k = ease(dt, P.possmooth);
    this.x += (cx - this.x) * k; this.foot_x += (fx - this.foot_x) * k;
    this.x0 += (x0 - this.x0) * k; this.x1 += (x1 - this.x1) * k;
    this.foot_v += (foot_r / h - this.foot_v) * k; this.top_v += (top_r / h - this.top_v) * k;
    this.height += (height - this.height) * ease(dt, 0.08);
    this.width += (width - this.width) * ease(dt, 0.08);
    // crouch: distance-invariant height / head-width ratio
    this.clipped = top_r >= h - 1;
    const edge = x0 < 0.03 || x1 > 0.97;
    const r_now = headw > 0 ? height / headw : 0;
    let target;
    if (!this.clipped && !edge && headw >= Math.max(0.03, 0.25 * width) && r_now > 1.5 && r_now < 16) {
      this.r_hist.push(r_now);
      if (this.r_hist.length > 7) this.r_hist.shift();
      this.ratio = median(this.r_hist);
      this.stand_t += dt;
      if ((this.stand_t >= 0.05 || !this.stand_buf.length) && this.speed < 0.3) {
        this.stand_t = 0;
        const nb = Math.max(10, Math.floor(P.standmemory * 20));
        this.stand_buf.push(this.ratio);
        if (this.stand_buf.length > nb) this.stand_buf.splice(0, this.stand_buf.length - nb);
      }
      if (this.stand_buf.length) {
        this.stand_h = Math.max(percentile(this.stand_buf, 85), 1e-3);
        this.rel_h = clamp(this.ratio / this.stand_h, 0, 1.5);
        target = clamp((1 - this.rel_h - P.crouchdead) / Math.max(P.crouchsens, 0.05), 0, 1);
      } else target = 0;
    } else if (this.clipped) { this.r_hist = []; this.rel_h = 1; target = 0; }
    else target = this.crouch;
    this.crouch += (target - this.crouch) * ease(dt, P.crouchsmooth);
    // velocity: least-squares slope of the raw centroid over the last velwindow s
    this.xs.push([this.t, cx]);
    while (this.xs.length > 2 && this.t - this.xs[0][0] > P.velwindow) this.xs.shift();
    let slope = 0;
    if (this.xs.length >= 3) {
      let mt = 0, mx = 0;
      for (const [a, b] of this.xs) { mt += a; mx += b; }
      mt /= this.xs.length; mx /= this.xs.length;
      let num = 0, den = 0;
      for (const [a, b] of this.xs) { num += (a - mt) * (b - mx); den += (a - mt) * (a - mt); }
      slope = num / Math.max(den, 1e-9);
    }
    this.vx += (slope - this.vx) * ease(dt, 0.05);
    // in-place motion: silhouette change per frame relative to body area
    let change = 0;
    if (this.prev && this.prev.length === mask.length) {
      let xo = 0;
      for (let i = 0; i < mask.length; i++) if (this.prev[i] !== mask[i]) xo++;
      change = xo / Math.max(tot, 1);
    }
    change = synthetic ? synth_motion : change / Math.max(dt * 60, 1e-3);
    this.motion += (change - this.motion) * ease(dt, P.motionsmooth);
    this.prev = mask;
    this.speed = this._speed(P);
    // body profile for erasure: per occupied column, the top of the body
    const cu = [], ct = [];
    for (let x = 0; x < w; x++) {
      if (cols[x] <= 0.5) continue;
      let top = 0;
      for (let y = h - 1; y >= 0; y--) if (mask[y * w + x]) { top = y + 1; break; }
      cu.push(u(x)); ct.push(top / h);
    }
    this.cols_u = Float64Array.from(cu); this.cols_top = Float64Array.from(ct);
  }
  _speed(P) {
    let m = Math.max(Math.abs(this.vx) * P.movesens, this.motion * P.motionsens);
    const dz = P.deadzone;
    m = Math.max(0, m - dz) / Math.max(P.speedfull - dz, 1e-3);
    return clamp(m, 0, 1);
  }
}

// =========================================================================== GROWTH RULE
function shapePitch(p, contrast) {
  const x = 2 * clamp(p, 0, 1) - 1;
  return 0.5 + 0.5 * Math.sign(x) * Math.pow(Math.abs(x), 1 / Math.max(contrast, 0.2));
}

/* The recursive rule, breadth-first: each branch gets an apex continuation or a fork at its end, plus
   lateral children along it; heading along a branch h + b s + c s^2 (bend + tropism, wiggle). */
function branchRule(rng, q, o) {
  const { ang, depth, nlat, apex_w, lr, asym, curv, rnd, cap } = o;
  const sx = [0], sy = [0], head = [PI / 2 + rng.normal(0, 0.05 * (1 + rnd))], length = [o.trunk], gen = [0],
    parent = [-1], tatt = [0], bend = [curv * rng.normal(0, 0.3)], bend2 = [curv * o.wiggle * rng.normal(0, 0.4)];
  let qi = 0;
  while (qi < sx.length && sx.length < cap) {
    const b = qi++;
    if (gen[b] >= depth) continue;
    const L = length[b], h = head[b], n = gen[b], bb = bend[b], cc = bend2[b], x0 = sx[b], y0 = sy[b];
    const at = t => {
      let x = x0, y = y0; const ds = t / 4;
      for (let i = 0; i < 4; i++) { const sm = (i + 0.5) * ds, a = h + bb * sm + cc * sm * sm; x += L * ds * Math.cos(a); y += L * ds * Math.sin(a); }
      return [x, y, h + bb * t + cc * t * t];
    };
    const kids = [];
    const ha = at(1)[2];
    const ang_n = ang * Math.pow(o.angdecay, n);
    const s0 = rng.random() < 0.5 ? 1 : -1;
    if (rng.random() < apex_w) {
      kids.push([1, ha + s0 * ang * 0.2 * asym + rng.normal(0, 0.04 * rnd), lerp(lr, 0.88, q) * (1 + rng.normal(0, rnd * 0.25))]);
      if (q < 0.75 && rng.random() < (1 - q) * 0.6) kids.push([1, ha - s0 * ang_n, lr * 0.8 * (1 + rng.normal(0, rnd * 0.3))]);
    } else {
      for (const sd of [s0, -s0]) {
        const a_k = ang_n * (1 + asym * 0.5 * sd * s0) * (1 + rng.normal(0, rnd * 0.4));
        const r_k = lr * (1 + asym * 0.35 * sd * s0) * (1 + rng.normal(0, rnd * 0.3));
        kids.push([1, ha + sd * a_k, r_k]);
      }
      if (o.third && rng.random() < o.third) kids.push([1, ha + rng.normal(0, ang * 0.15), lr * 0.92]);
    }
    for (let k = 0; k < nlat; k++) {
      const t = 0.25 + 0.67 * (k + 0.5) / nlat, sd = k % 2 === 0 ? s0 : -s0;
      const hk = at(t)[2], la = o.latang * (1 + rng.normal(0, rnd * 0.3));
      kids.push([t, hk + sd * la, lerp(0.55, 0.42, q) * (1 - 0.35 * t) * (1 + rng.normal(0, rnd * 0.3))]);
    }
    for (let [t, hk, ratio] of kids) {
      if (sx.length >= cap) break;
      const pt = at(t);
      hk = clamp(hk, -0.2, PI + 0.2);
      sx.push(pt[0]); sy.push(pt[1]); head.push(hk); length.push(L * Math.max(0.12, ratio)); gen.push(n + 1);
      parent.push(b); tatt.push(t);
      const up = Math.sin(PI / 2 - hk) * o.tropism * curv;
      bend.push(curv * rng.normal(0, 0.5) + up);
      bend2.push(curv * o.wiggle * rng.normal(0, 0.6));
    }
  }
  return { sx, sy, head, length, gen, parent, tatt, bend, bend2 };
}

/* Sample each branch at K_SUB + 1 points by integrating its heading. pts[(b*(K+1)+k)*2 + {0,1}] */
function arcs(r, sub = 6) {
  const nb = r.sx.length, n = K_SUB * sub, pts = new Float64Array(nb * (K_SUB + 1) * 2);
  for (let b = 0; b < nb; b++) {
    let x = r.sx[b], y = r.sy[b];
    const o = b * (K_SUB + 1) * 2;
    pts[o] = x; pts[o + 1] = y;
    for (let i = 0; i < n; i++) {
      const sm = (i + 0.5) / n, a = r.head[b] + r.bend[b] * sm + r.bend2[b] * sm * sm;
      x += r.length[b] * Math.cos(a) / n; y += r.length[b] * Math.sin(a) / n;
      if ((i + 1) % sub === 0) { const k = (i + 1) / sub; pts[o + 2 * k] = x; pts[o + 2 * k + 1] = y; }
    }
  }
  return pts;
}

/* Pipe-model tapering: w_parent^D = sum w_child^D; every branch tapers along itself by `taper`. */
function widths(parent, tatt, length, base_w, taper, pipe) {
  const nb = parent.length, w0 = new Float64Array(nb), w1 = new Float64Array(nb), endsum = new Float64Array(nb);
  for (let b = 0; b < nb; b++) if (parent[b] >= 0 && tatt[b] >= 0.999) endsum[parent[b]] += length[b];
  const inv = 1 / Math.max(pipe, 0.5);
  for (let b = 0; b < nb; b++) {
    const p = parent[b];
    if (p < 0) w0[b] = base_w;
    else if (tatt[b] >= 0.999) w0[b] = w1[p] * Math.pow(length[b] / Math.max(endsum[p], 1e-9), inv);
    else {
      const wp = w0[p] + (w1[p] - w0[p]) * tatt[b];
      w0[b] = wp * Math.pow(length[b] / (length[b] + (1 - tatt[b]) * length[p]), inv);
    }
    w1[b] = w0[b] * taper;
  }
  return [w0, w1];
}

function plantSize(loud, P, layer = 0) {
  const f = Math.pow(clamp(loud, 0, 1), P.sizecurve);
  const h = lerp(P.sizemin, P.sizemax, f) * P.scale * (layer ? P.backscale : 1);
  return [Math.min(h, 0.985 - P.ground), f];
}

function maxAbsX(pts, mask) {
  let m = 0;
  for (let b = 0, n = pts.length / ((K_SUB + 1) * 2); b < n; b++) {
    if (mask && !mask(b)) continue;
    for (let k = 0; k <= K_SUB; k++) m = Math.max(m, Math.abs(pts[(b * (K_SUB + 1) + k) * 2]));
  }
  return m;
}
function maxY(pts) { let m = -1e9; for (let i = 1; i < pts.length; i += 2) m = Math.max(m, pts[i]); return m; }

/* Pitch -> species (q), loudness -> size, crouch -> thickness; roots by the same rule mirrored below ground. */
function generatePlant(seed, pitch, loud, crouch, P, layer = 0) {
  const rng = new RNG(seed);
  const q = shapePitch(pitch, P.pitchcontrast);
  let [target_h, sf] = plantSize(loud, P, layer);
  const giant = layer === 0 && loud >= P.giantloud && new RNG(seed + 991).random() < P.giantchance;
  if (giant) target_h = Math.min(lerp(P.sizemin, P.sizemax, sf) * P.scale * P.giantscale, 1.45 - P.ground);
  const depth = Math.round(lerp(P.depthlow, P.depthhigh, q)) - Math.round(2 * (1 - sf)) + (giant ? 1 : 0);
  const o = {
    ang: lerp(P.anglelow, P.anglehigh, q) * PI / 180, depth: Math.max(2, depth),
    nlat: Math.round(P.lateralmax * Math.pow(q, 1.2)), apex_w: smoothstep(0.3, 0.7, q),
    lr: P.lengthratio + lerp(0.05, -0.04, q), asym: P.asymmetry, curv: P.curvature * lerp(0.8, 0.55, q),
    wiggle: P.wiggle, tropism: P.tropism, rnd: P.randomness, latang: lerp(55, 36, q) * PI / 180,
    third: q > 0.2 && q < 0.65 ? 0.3 : 0, trunk: lerp(0.38, 1, q), angdecay: lerp(0.9, 1, q),
    cap: Math.max(8, Math.floor(P.maxbranches * lerp(0.3, 1, sf) * lerp(0.6, 1, q) * (giant ? 1.3 : 1))),
  };
  const crown = branchRule(rng, q, o);
  let pts = arcs(crown);
  const s = target_h / Math.max(maxY(pts), 1e-3), sxs = s * lerp(P.spreadlow, P.spreadhigh, q);
  for (let i = 0; i < pts.length; i += 2) { pts[i] *= sxs; pts[i + 1] *= s; }
  const base_w = lerp(P.thickmin, P.thickmax, crouch) * Math.pow(target_h / 0.5, 0.7);
  let [w0, w1] = widths(crown.parent, crown.tatt, crown.length, base_w, P.taper, P.pipe);
  let parent = crown.parent.slice(), tatt = crown.tatt.slice(), gen = crown.gen.slice();
  let isroot = new Array(parent.length).fill(0);
  if (P.roots && P.rootcomplexity > 0) {
    const ro = Object.assign({}, o, {
      ang: Math.min(80 * PI / 180, o.ang * 1.3), depth: Math.max(2, o.depth - 2), nlat: Math.round(o.nlat * 0.6),
      curv: o.curv * 1.6 + 0.15, lr: Math.min(0.85, P.lengthratio + 0.04), apex_w: o.apex_w * 0.7,
      cap: Math.max(4, Math.floor(o.cap * P.rootcomplexity)),
    });
    const root = branchRule(rng, q, ro);
    const rp = arcs(root);
    const rs = P.ground * 0.94 * P.rootdepth * lerp(0.45, 1, sf) / Math.max(maxY(rp), 1e-3);
    for (let i = 0; i < rp.length; i += 2) { rp[i] *= rs * P.rootspread; rp[i + 1] *= -rs; }
    const crown_half = maxAbsX(pts), rhalf = maxAbsX(rp);
    if (rhalf > 1.3 * crown_half) { const f = 1.3 * crown_half / rhalf; for (let i = 0; i < rp.length; i += 2) rp[i] *= f; }
    const [rw0, rw1] = widths(root.parent, root.tatt, root.length, base_w * P.rootthick, P.taper, P.pipe);
    const off = parent.length;
    const np_ = new Float64Array(pts.length + rp.length); np_.set(pts); np_.set(rp, pts.length); pts = np_;
    const cat = (a, b) => { const r = new Float64Array(a.length + b.length); r.set(a); r.set(b, a.length); return r; };
    w0 = cat(w0, rw0); w1 = cat(w1, rw1);
    parent = parent.concat(root.parent.map(p => (p >= 0 ? p + off : -1)));
    tatt = tatt.concat(root.tatt); gen = gen.concat(root.gen);
    isroot = isroot.concat(new Array(root.parent.length).fill(1));
  }
  const nb = parent.length, L = new Float64Array(nb);
  for (let b = 0; b < nb; b++) {
    let s_ = 0;
    for (let k = 0; k < K_SUB; k++) {
      const i = (b * (K_SUB + 1) + k) * 2;
      s_ += Math.hypot(pts[i + 2] - pts[i], pts[i + 3] - pts[i + 1]);
    }
    L[b] = s_;
  }
  return { pts, L, w0, w1, parent: Int32Array.from(parent), tatt: Float64Array.from(tatt), gen: Int32Array.from(gen),
    nb, isroot: Uint8Array.from(isroot), q, size: target_h, giant };
}

class Plant {
  constructor(x, seed, pitch, loud, crouch, P, layer = 0) {
    const d = generatePlant(seed, pitch, loud, crouch, P, layer);
    Object.assign(this, { x, seed, pitch, loud, crouch, layer, q: d.q, size: d.size, giant: d.giant, pts: d.pts,
      w0: d.w0, w1: d.w1, parent: d.parent, tatt: d.tatt, gen: d.gen, isroot: d.isroot, nb: d.nb });
    this.L = d.L.map(v => Math.max(v, 1e-4));
    this.rmul = Float64Array.from(d.isroot, r => (r ? P.rootrate : 1));
    this.g = new Float64Array(this.nb);
    this.act = new Float64Array(this.nb);
    this.halfw = maxAbsX(this.pts, b => !this.isroot[b]) + 0.02;
    this.extent = maxAbsX(this.pts) + 0.02;
    this.height = maxY(this.pts);
    let gc = 1, gr = 1;
    for (let b = 0; b < this.nb; b++) { if (this.isroot[b]) gr = Math.max(gr, this.gen[b]); else gc = Math.max(gc, this.gen[b]); }
    this.genf = Float64Array.from(this.gen, (g, b) => g / (this.isroot[b] ? gr : gc));
    this.tone = 1 - 0.07 * new RNG(seed + 17).random();
  }
  P(b, k) { return (b * (K_SUB + 1) + k) * 2; }
  complete() { for (let b = 0; b < this.nb; b++) if (this.g[b] < 0.999) return false; return true; }
  empty() { for (let b = 0; b < this.nb; b++) if (this.g[b] > 1e-6) return false; return true; }
  grow(rate, dt) {
    if (rate <= 0) return 0;
    const g = this.g, ng = Float64Array.from(g);
    let n = 0;
    for (let b = 0; b < this.nb; b++) {
      const p = this.parent[b], pg = p >= 0 ? g[p] : 1;
      if (g[b] < 1 && pg >= this.tatt[b] - 1e-9) {
        ng[b] = Math.min(1, g[b] + rate * this.rmul[b] * dt / this.L[b]); this.act[b] = 1; n++;
      }
    }
    this.g = ng;
    return n;
  }
  tip(b) {
    const f = this.g[b] * K_SUB, i = clamp(Math.floor(f), 0, K_SUB - 1), fr = f - i;
    const a = this.P(b, i), c = this.P(b, i + 1), p = this.pts;
    return [p[a] + (p[c] - p[a]) * fr, p[a + 1] + (p[c + 1] - p[a + 1]) * fr];
  }
  inherit(pr, k) {            // parents always precede children in index order
    for (let b = 0; b < this.nb; b++) { const p = this.parent[b]; if (p >= 0) pr[b] = Math.max(pr[b], k * pr[p]); }
    return pr;
  }
  /* Reverse growth: a branch may only shorten down to the furthest attachment of a still-visible child
     (or a root connection pinned to it), so the finest branches retract first. */
  erode(pr, rate, dt, pins) {
    const gmin = new Float64Array(this.nb);
    for (let b = 0; b < this.nb; b++) {
      const p = this.parent[b];
      if (p >= 0 && this.g[b] > 1e-6 && this.tatt[b] > gmin[p]) gmin[p] = this.tatt[b];
    }
    if (pins) for (let b = 0; b < this.nb; b++) if (pins[b] > gmin[b]) gmin[b] = pins[b];
    let n = 0;
    for (let b = 0; b < this.nb; b++) {
      if (pr[b] <= 1e-4) continue;
      const dec = rate * pr[b] * dt / this.L[b];
      const ng = Math.max(Math.min(this.g[b], Math.max(gmin[b], this.g[b] - dec)), 0);
      if (ng < this.g[b] - 1e-9) { this.act[b] = -1; n++; }
      this.g[b] = ng;
    }
    return n;
  }
  fade(dt) {
    const k = 1 - ease(dt, 0.25);
    for (let b = 0; b < this.nb; b++) if (this.act[b]) { this.act[b] *= k; if (Math.abs(this.act[b]) < 0.02) this.act[b] = 0; }
  }
}

/* A connecting root from root tip `ba` of plant a to fraction tb of root branch `bb` of plant b (quadratic,
   sagging); grows only while someone sings, pins both ends during erasure. */
class Link {
  constructor(a, ba, b, bb, tb, P) {
    Object.assign(this, { a, ba, b, bb, tb });
    const pa = a.pts, i0 = a.P(ba, K_SUB), k = Math.min(Math.round(tb * K_SUB), K_SUB), i2 = b.P(bb, k);
    const p0 = [pa[i0] + a.x, pa[i0 + 1]], p2 = [b.pts[i2] + b.x, b.pts[i2 + 1]];
    const d = Math.hypot(p2[0] - p0[0], p2[1] - p0[1]);
    const im = a.P(ba, K_SUB - 1);
    let hx = pa[i0] - pa[im], hy = pa[i0 + 1] - pa[im + 1];
    const hl = Math.max(Math.hypot(hx, hy), 1e-9); hx /= hl; hy /= hl;
    const p1 = [p0[0] + hx * d * 0.5, p0[1] + hy * d * 0.5 - P.rootsag * d];
    this.pts = [];
    for (let i = 0; i <= K_SUB; i++) {
      const t = i / K_SUB, u = 1 - t;
      this.pts.push([u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]]);
    }
    let L = 0;
    for (let i = 0; i < K_SUB; i++) L += Math.hypot(this.pts[i + 1][0] - this.pts[i][0], this.pts[i + 1][1] - this.pts[i][1]);
    this.L = Math.max(L, 1e-4);
    this.w = Math.max(Math.min(a.w1[ba], b.w0[bb]) * 0.9, 1e-5);
    this.g = 0; this.act = 0;
  }
  point(g) {
    const f = clamp(g, 0, 1) * K_SUB, i = Math.min(Math.floor(f), K_SUB - 1), p = this.pts;
    return [p[i][0] + (p[i + 1][0] - p[i][0]) * (f - i), p[i][1] + (p[i + 1][1] - p[i][1]) * (f - i)];
  }
  ok() { return this.a.g[this.ba] >= 0.999 && this.b.g[this.bb] >= this.tb; }
  grow(rate, dt) { if (this.g < 1 && this.ok()) { this.g = Math.min(1, this.g + rate * dt / this.L); this.act = 1; } }
  erode(pr, rate, dt) { if (this.g > 0) { this.g = Math.max(0, this.g - rate * pr * dt / this.L); this.act = -1; } }
}

// =========================================================================== FOREST / WORLD
class Forest {
  constructor(sr) {
    this.audio = new Audio(sr);
    this.vision = new Vision();
    this.inst = new Float32Array(MAXSEG * 8);
    this.nseg = 0;
    this.ground = 0.15;
    this.test_x = 0.5; this.test_dir = 1;
    this.resets = 0;
    this.reset_all(null);
  }
  reset_all(P) {
    this.plants = []; this.links = []; this.link_t = 0;
    this.world_w = (P ? P.worldwidth : 5) * A;
    this.vx = (this.world_w - A) / 2;
    this.absent_t = 0; this.seed_n = 1; this.mode = 'absent'; this.grow_rate = 0; this.erase_rate = 0;
    this.current = null; this.nseg = 0; this.resets++; this.vocal_t = 0;
  }
  /* img: a new camera frame (or null when there is none this display frame); imgDt: time since the last one */
  step(dt, P, img = null, imgDt = dt) {
    dt = clamp(dt, 1e-3, 0.1);
    this.world_w = P.worldwidth * A;
    this.ground = P.ground;
    const au = this.audio, V = this.vision;
    if (P.testmode) au.push(au.synth(dt, P.testfreq, P.testvoice ? P.testlevel : 0));
    au.update(dt, P);
    if (P.testmode) {
      const d = P.testx - this.test_x, st = Math.max(P.testspeed, 0.05) * dt;
      this.test_x += clamp(d, -st, st);
      V.synthetic(dt, P, this.test_x, P.testpresent, P.testheight, P.testmotion || 0);
    } else if (img) V.update(img, clamp(imgDt, 1e-3, 0.2), P);
    // inactivity reset
    if (V.present && V.speed > 0) this.absent_t = 0;
    else {
      this.absent_t += dt;
      if (this.absent_t >= P.absencetimeout && (this.plants.length || Math.abs(this.vx - (this.world_w - A) / 2) > 1e-6)) {
        this.reset_all(P); this.absent_t = 0;
      }
    }
    // viewport scrolling: edge zones of the camera frame
    if (V.present) {
      const ez = P.edgezone, u = V.x;
      let push = 0;
      if (u < ez) push = -(ez - u) / ez; else if (u > 1 - ez) push = (u - (1 - ez)) / ez;
      this.vx = clamp(this.vx + push * P.scrollspeed * A * dt, 0, Math.max(0, this.world_w - A));
    }
    const foot_wx = this.vx + V.foot_x * A;
    const vocal = au.active;
    this.vocal_t = vocal ? this.vocal_t + dt : 0;
    const speed = V.speed;
    this.grow_rate = this.erase_rate = 0;
    if (!V.present) this.mode = 'absent';
    else if (vocal) {
      this.mode = 'create';
      this.grow_rate = lerp(P.growmin, P.growmax, speed);
      if (this.vocal_t >= P.spawndelay) this._create(dt, P, foot_wx);
    } else if (speed > 0 && au.silent_t < P.erasedelay) this.mode = 'pause';
    else if (speed > 0) { this.mode = 'erase'; this.erase_rate = P.erasespeed * speed; this._erase(dt, P); }
    else this.mode = 'observe';
    for (const p of this.plants) p.fade(dt);
    if (P.rootlinks) {
      this.link_t += dt;
      if (this.link_t >= 0.25 && this.mode === 'create') { this.link_t = 0; this._linkScan(P); }
      if (this.mode === 'create') for (const ln of this.links) ln.grow(this.grow_rate * P.rootrate, dt);
      for (const ln of this.links) {
        if (!ln.ok() && ln.g > 0 && this.mode !== 'erase') ln.g = 0;
        ln.act *= 1 - ease(dt, 0.25);
      }
    }
    this.plants = this.plants.filter(p => !p.empty() || p === this.current);
    const alive = new Set(this.plants);
    this.links = this.links.filter(l => alive.has(l.a) && alive.has(l.b) && (l.g > 1e-6 || l.ok()));
    this._pack(P);
  }
  _free(x, P, layer = 0) {
    const [h] = plantSize(this.audio.loud, P, layer);
    const q = shapePitch(this.audio.stable_pitch(), P.pitchcontrast);
    const new_half = 0.4 * h * lerp(P.spreadlow, P.spreadhigh, q);
    const ov = layer === 0 ? P.overlap : P.backoverlap;
    for (const p of this.plants) {
      if (p.empty()) continue;
      const d = Math.abs(p.x - x);
      if (p.layer === layer) { if (d < Math.max(P.minspacing, ov * (p.halfw + new_half))) return false; }
      else if (layer === 1 && d < Math.max(P.minspacing, 0.35 * p.halfw)) return false;
    }
    return true;
  }
  _layerFor(x, P) {
    if (this._free(x, P, 0)) return 0;
    if (P.backlayer && this._free(x, P, 1)) return 1;
    return null;
  }
  _create(dt, P, fx) {
    const V = this.vision;
    let cur = this.current;
    if (cur && (!this.plants.includes(cur) || Math.abs(cur.x - fx) > P.spawnspacing)) cur = null;
    if (!cur) {
      const near = this.plants.filter(p => Math.abs(p.x - fx) < Math.max(P.minspacing, 0.5 * p.halfw) && !p.complete());
      if (near.length) {
        near.sort((a, b) => a.layer - b.layer || Math.abs(a.x - fx) - Math.abs(b.x - fx));
        cur = near[0];
      } else {
        const lay = this._layerFor(fx, P);
        if (lay !== null) cur = this._spawn(fx, P, lay);
      }
    }
    if (cur && cur.complete()) {
      cur = null;
      const ahead = V.vx >= 0 ? 1 : -1;
      outer: for (let i = 0; i < 12; i++) {
        const d = lerp(P.minspacing, P.cultivateradius, i / 11);
        for (const x of [fx + ahead * d, fx - ahead * d]) {
          if (x > 0.05 && x < this.world_w - 0.05) {
            const lay = this._layerFor(x, P);
            if (lay !== null) { cur = this._spawn(x, P, lay); if (cur) break outer; }
          }
        }
      }
    }
    this.current = cur;
    if (cur) cur.grow(this.grow_rate, dt);
    for (const p of this.plants) if (p !== cur && Math.abs(p.x - fx) < P.growradius && !p.complete()) p.grow(this.grow_rate * 0.5, dt);
  }
  _spawn(x, P, layer = 0) {
    let tot = 0;
    for (const p of this.plants) tot += p.nb;
    if (tot > MAXSEG / K_SUB - 4000) return null;
    this.seed_n++;
    const seed = (this.seed_n * 7919 + Math.floor(x * 1000)) & 0x7fffffff;
    const p = new Plant(x, seed, this.audio.stable_pitch(), this.audio.loud, this.vision.crouch, P, layer);
    this.plants.push(p);
    return p;
  }
  /* Silent movement retracts what the body is near: pressure = clip(1 - d / eraseradius)^falloff, inherited
     down the hierarchy by eraseinherit per generation; root connections go first and pin their joints. */
  _erase(dt, P) {
    const V = this.vision, R = P.eraseradius, nc = V.cols_u.length;
    if (!nc) return;
    const bx = new Float64Array(nc), btop = new Float64Array(nc);
    let bmin = 1e9, bmax = -1e9;
    for (let i = 0; i < nc; i++) {
      bx[i] = this.vx + V.cols_u[i] * A; btop[i] = this.ground + (V.cols_top[i] - V.foot_v);
      bmin = Math.min(bmin, bx[i]); bmax = Math.max(bmax, bx[i]);
    }
    const prox = (X, Y) => {
      if (X < bmin - R || X > bmax + R) return 0;
      let d2 = 1e9;
      for (let i = 0; i < nc; i++) {
        const dx = X - bx[i]; if (dx * dx >= d2) continue;
        const dy = Math.max(Y - btop[i], 0), v = dx * dx + dy * dy;
        if (v < d2) d2 = v;
      }
      const d = Math.sqrt(d2);
      return d >= R ? 0 : Math.pow(1 - d / R, P.falloff);
    };
    const k = P.eraseinherit, prs = new Map();
    for (const p of this.plants) {
      if (p.x + p.extent < bmin - R || p.x - p.extent > bmax + R) continue;
      const pr = new Float64Array(p.nb);
      for (let b = 0; b < p.nb; b++) {
        if (p.g[b] <= 1e-6) continue;
        const [tx, ty] = p.tip(b), i0 = p.P(b, 0);
        const mx = (p.pts[i0] + tx) * 0.5, my = (p.pts[i0 + 1] + ty) * 0.5;
        pr[b] = Math.max(prox(p.x + tx, this.ground + ty), prox(p.x + mx, this.ground + my));
      }
      prs.set(p, p.inherit(pr, k));
    }
    if (P.rootlinks) for (const ln of this.links) {
      const pa = prs.get(ln.a), pb = prs.get(ln.b);
      let q = 0;
      if (pa) q = Math.max(q, pa[ln.ba]);
      if (pb) q = Math.max(q, pb[ln.bb]);
      if (ln.g > 0) { const t = ln.point(ln.g); q = Math.max(q, prox(t[0], this.ground + t[1])); }
      if (q > 1e-4) ln.erode(q, this.erase_rate, dt);
    }
    const pins = P.rootlinks ? this._pins() : new Map();
    for (const p of this.plants) { const pr = prs.get(p); if (pr) p.erode(pr, this.erase_rate, dt, pins.get(p)); }
  }
  _pins() {
    const pins = new Map();
    for (const ln of this.links) {
      if (ln.g <= 1e-6) continue;
      for (const [p, b, t] of [[ln.a, ln.ba, 1], [ln.b, ln.bb, ln.tb]]) {
        if (!pins.has(p)) pins.set(p, new Float64Array(p.nb));
        const arr = pins.get(p); arr[b] = Math.max(arr[b], t);
      }
    }
    return pins;
  }
  /* Inosculation: a fully grown root tip within rootjoin of a neighbour's grown root grows a connection to it. */
  _linkScan(P) {
    const R = P.rootjoin;
    const have = new Set();
    const count = new Map();
    const key = (a, b) => (a.seed < b.seed ? a.seed + ':' + b.seed : b.seed + ':' + a.seed);
    for (const l of this.links) {
      have.add(l.a.seed + '/' + l.ba); have.add(l.b.seed + '/' + l.bb);
      count.set(key(l.a, l.b), (count.get(key(l.a, l.b)) || 0) + 1);
    }
    const plants = this.plants.filter(p => p.isroot.some(v => v));
    for (let i = 0; i < plants.length; i++) for (let j = i + 1; j < plants.length; j++) {
      const a = plants[i], b = plants[j];
      if (Math.abs(a.x - b.x) > a.extent + b.extent) continue;
      let room = P.maxlinks - (count.get(key(a, b)) || 0);
      if (room <= 0) continue;
      for (const [src, dst] of [[a, b], [b, a]]) {
        if (room <= 0) break;
        const haskid = new Uint8Array(src.nb);
        for (let k = 0; k < src.nb; k++) if (src.parent[k] >= 0) haskid[src.parent[k]] = 1;
        const tips = [];
        for (let k = 0; k < src.nb; k++) if (src.isroot[k] && src.g[k] >= 0.999 && !haskid[k]) {
          const ii = src.P(k, K_SUB);
          tips.push([k, src.pts[ii] + src.x, src.pts[ii + 1]]);
        }
        if (!tips.length) continue;
        // candidate dst points (grown roots) in the overlap zone
        let tmin = 1e9, tmax = -1e9;
        for (const t of tips) { tmin = Math.min(tmin, t[1]); tmax = Math.max(tmax, t[1]); }
        const cand = [];
        for (let k = 0; k < dst.nb; k++) {
          if (!dst.isroot[k] || dst.g[k] <= 0.5) continue;
          for (let m = 0; m <= K_SUB; m++) {
            const ii = dst.P(k, m), X = dst.pts[ii] + dst.x;
            if (X > tmin - R && X < tmax + R) cand.push([k, m, X, dst.pts[ii + 1]]);
          }
        }
        if (!cand.length) continue;
        const best = tips.map(t => {
          let bd = 1e18, bc = null;
          for (const c of cand) { const d2 = (t[1] - c[2]) ** 2 + (t[2] - c[3]) ** 2; if (d2 < bd) { bd = d2; bc = c; } }
          return [Math.sqrt(bd), t, bc];
        }).sort((u, v) => u[0] - v[0]);
        const chosen = [];
        for (const [dm, t, c] of best) {
          if (dm > R || room <= 0) break;
          if (dm < 0.03 || have.has(src.seed + '/' + t[0])) continue;
          if (chosen.some(o => Math.hypot(t[1] - o[1], t[2] - o[2]) < R)) continue;
          const tb = c[1] / K_SUB;
          if (dst.g[c[0]] < tb) continue;
          this.links.push(new Link(src, t[0], dst, c[0], tb, P));
          have.add(src.seed + '/' + t[0]); chosen.push(t); room--;
        }
      }
    }
  }
  /* Every visible branch -> K_SUB tapered sub-segments (x0, y0, x1, y1, r0, r1, lum0, lum1). Grey only:
     base = basegray tone (backgray) (1 - twigdim gen/depth); growing tips glow toward white. */
  _pack(P) {
    const S = this.inst, lo = this.vx - 0.05, hi = this.vx + A + 0.05, ground = this.ground, ls = P.linescale;
    const tg = P.tipglow, tl = Math.max(P.tiplength, 1e-3), hl = P.hairline;
    let n = 0;
    const push = (x0, y0, x1, y1, r0, r1, l0, l1) => {
      if (n >= MAXSEG) return;
      const o = n * 8;
      S[o] = x0; S[o + 1] = y0; S[o + 2] = x1; S[o + 3] = y1; S[o + 4] = r0; S[o + 5] = r1; S[o + 6] = l0; S[o + 7] = l1;
      n++;
    };
    const order = this.plants.slice().sort((a, b) => b.layer - a.layer);
    for (const p of order) {
      if (p.x + p.extent < lo || p.x - p.extent > hi) continue;
      const wsc = ls * (p.layer ? P.backthin : 1), ox = p.x - this.vx, pts = p.pts;
      for (let b = 0; b < p.nb; b++) {
        const g = p.g[b];
        if (g <= 1e-6) continue;
        const w0 = Math.max(p.w0[b] * wsc, hl), w1 = Math.max(p.w1[b] * wsc, hl);
        const base = P.basegray * p.tone * (p.layer ? P.backgray : 1) * (1 - P.twigdim * p.genf[b]);
        const act = Math.abs(p.act[b]), Lb = p.L[b];
        const lumAt = pos => base + (1 - base) * tg * act * Math.exp(-Math.max(g - pos, 0) * Lb / tl);
        for (let k = 0; k < K_SUB; k++) {
          const f = clamp(g * K_SUB - k, 0, 1);
          if (f <= 0) break;
          const i = p.P(b, k), ax = pts[i], ay = pts[i + 1];
          const bx = ax + (pts[i + 2] - ax) * f, by = ay + (pts[i + 3] - ay) * f;
          push(ax + ox, ay + ground, bx + ox, by + ground,
            w0 + (w1 - w0) * (k / K_SUB), w0 + (w1 - w0) * ((k + f) / K_SUB), lumAt(k / K_SUB), lumAt((k + f) / K_SUB));
        }
      }
    }
    if (P.rootlinks) {
      const base0 = P.basegray * (1 - P.twigdim * 0.8);
      for (const ln of this.links) {
        if (ln.g <= 1e-6) continue;
        let xmin = 1e9, xmax = -1e9;
        for (const q of ln.pts) { xmin = Math.min(xmin, q[0]); xmax = Math.max(xmax, q[0]); }
        if (xmax < lo || xmin > hi) continue;
        const back = ln.a.layer || ln.b.layer;
        const base = base0 * (back ? P.backgray : 1);
        const w = Math.max(ln.w * ls * (back ? P.backthin : 1), hl);
        const lumL = pos => base + (1 - base) * tg * Math.abs(ln.act) * Math.exp(-Math.max(ln.g - pos, 0) * ln.L / tl);
        for (let k = 0; k < K_SUB; k++) {
          const f = clamp(ln.g * K_SUB - k, 0, 1);
          if (f <= 0) break;
          const a = ln.pts[k], c = ln.pts[k + 1];
          push(a[0] - this.vx, a[1] + ground, a[0] + (c[0] - a[0]) * f - this.vx, a[1] + (c[1] - a[1]) * f + ground,
            w, w, lumL(k / K_SUB), lumL((k + f) / K_SUB));
        }
      }
    }
    this.nseg = n;
  }
  /* Same rows as the TouchDesigner diagnostics overlay (ff_core.Forest.diag). */
  diag() {
    const a = this.audio, v = this.vision, front = this.plants.filter(p => p.layer === 0).length;
    const nb = this.plants.reduce((s, p) => s + p.nb, 0), nl = this.links.filter(l => l.g > 0).length;
    const sg = x => (x >= 0 ? '+' : '') + x.toFixed(2);
    return [
      ['f0 (Hz)', a.semi !== null ? a.f0.toFixed(1) : '-'],
      ['pitch confidence', a.conf.toFixed(2)],
      ['pitch normalised', a.pnorm.toFixed(2)],
      ['level (dB)', `${a.env.toFixed(1)}  floor ${a.nf.toFixed(1)}  gate ${a.g_on.toFixed(0)}/${a.g_off.toFixed(0)}`],
      ['loudness', a.loud.toFixed(2)],
      ['vocal activity', a.active ? 'ON' : 'off'],
      ['presence', v.present ? 'YES' : 'no'],
      ['body x / foot x', `${v.x.toFixed(2)} / ${v.foot_x.toFixed(2)}`],
      ['velocity (frames/s)', sg(v.vx)],
      ['motion energy', v.motion.toFixed(2)],
      ['movement speed', v.speed.toFixed(2)],
      ['height / width ratio', `${v.ratio.toFixed(2)} (standing ${(v.stand_h || 0).toFixed(2)})` + (v.clipped ? '  head above frame' : '')],
      ['relative height', v.rel_h.toFixed(2)],
      ['crouch', v.crouch.toFixed(2)],
      ['camera noise', v.noise.toFixed(3) + (v.calibrating && v.bg !== null ? `  (calibrating ${(v.calProgress * 100).toFixed(0)}%)` : '')],
      ['mode', this.mode],
      ['growth rate', this.grow_rate.toFixed(3)],
      ['erasure rate', this.erase_rate.toFixed(3)],
      ['world position', `${(this.vx / Math.max(this.world_w - A, 1e-6)).toFixed(2)}  (vx ${this.vx.toFixed(2)} / ${(this.world_w - A).toFixed(2)})`],
      ['structures', `${this.plants.length} (${front} front, ${this.plants.length - front} back)  ${nb} branches, ${nl} root links`],
      ['segments drawn', String(this.nseg)],
      ['inactive for (s)', this.absent_t.toFixed(1)],
    ];
  }
}

const DEFAULTS = {
  anglelow: 48, anglehigh: 14, depthlow: 8, depthhigh: 10, lengthratio: 0.76, taper: 0.78, curvature: 0.35,
  asymmetry: 0.4, randomness: 0.25, scale: 1, maxbranches: 2600, minspacing: 0.2, overlap: 0.5,
  pitchcontrast: 1.8, lateralmax: 5, wiggle: 0.6, tropism: 0.35, pipe: 2.3,
  giantchance: 0.15, giantscale: 1.45, giantloud: 0.6, spreadlow: 1.15, spreadhigh: 0.95, hairline: 0.00045,
  roots: 1, ground: 0.15, rootrate: 0.4, rootdepth: 0.9, rootlinks: 1, rootjoin: 0.22, maxlinks: 3, rootsag: 0.3,
  eraseinherit: 0.85, rootspread: 2.2, rootcomplexity: 0.35, rootthick: 0.7,
  backlayer: 1, backscale: 0.62, backgray: 0.45, backthin: 0.6, backoverlap: 0.7, linescale: 1,
  basegray: 0.85, twigdim: 0.22, tipglow: 0.6, tiplength: 0.05,
  micsensitivity: 1, gateon: -48, gateoff: -55, attack: 0.12, release: 0.45, pitchconf: 0.55,
  pitchmin: 80, pitchmax: 700, pitchsmooth: 0.15, loudrange: 14, loudsmooth: 0.2, octavehold: 0.15,
  autogate: 1, gatemargin: 9, gatehyst: 4, loudoffset: 6, pitchlow: 120, pitchhigh: 400, pitchwindow: 0.5,
  erasedelay: 0.8,
  detectsens: 0.08, presencemin: 0.01, presencemax: 1, lostgrace: 1, possmooth: 0.06, movesens: 1,
  motionsens: 0.25, deadzone: 0.06, speedfull: 0.6, standmemory: 60, crouchsens: 0.3, crouchdead: 0.15,
  masksmooth: 0.05, singlebody: 1, texw: 1, noisek: 4, calframes: 40,
  fillbody: 1, shifttol: 1, healtime: 20, velwindow: 0.2, motionsmooth: 0.12, crouchsmooth: 0.2, headband: 0.1667,
  growmin: 0.03, growmax: 0.32, sizemin: 0.15, sizemax: 0.82, sizecurve: 0.6, thickmin: 0.0018, thickmax: 0.011,
  spawndelay: 0.35, eraseradius: 0.12, erasespeed: 0.5, falloff: 1.5, spawnspacing: 0.12, growradius: 0.25, cultivateradius: 0.6,
  worldwidth: 5, edgezone: 0.15, scrollspeed: 0.35, absencetimeout: 30,
  testmode: 0, testvoice: 0, testfreq: 220, testlevel: 0.05, testpresent: 1, testx: 0.5, testspeed: 0.6, testheight: 1,
};

const api = { A, K_SUB, MAXSEG, VW, VH, RNG, yin, Audio, Vision, shapePitch, generatePlant, Plant, Link, Forest, DEFAULTS, spanFill, mainBody };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
else root.FF = api;
})(typeof window !== 'undefined' ? window : globalThis);
