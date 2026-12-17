/*
 Synthetic tests for the depth feature of forest-core.js (no camera, no microphone, no browser).
   node tests/depth-tests.js [path/to/reference-core-before-depth.js]
 The synthetic visitor (Vision.synthetic) is drawn at a distance from the camera (testdepth 0 near .. 1 far, the
 body shrinking as 1 / distance) and read back through the same head-width depth estimate the camera uses.
*/
const path = require('path');
const FF = require(path.join(__dirname, '..', 'forest-core.js'));
const REF = process.argv[2] || path.join(__dirname, '..', '..', 'backups', 'fractal_forest_web_before_depth', 'forest-core.js');
const DT = 1 / 60;
const results = [];
const check = (name, ok, detail) => { results.push(ok); console.log(`[${ok ? 'PASS' : 'FAIL'}] ${name}: ${detail}`); };
const f3 = v => v.toFixed(3);

function make(over = {}) {
  const P = Object.assign({}, FF.DEFAULTS, {testmode: 1, testvoice: 0, testpresent: 1, testx: 0.5, depthnear: 0.07, depthfar: 0.07 / 2.2, presencemin: 0.004}, over);
  const F = new FF.Forest(48000);
  F.reset_all(P);
  return [F, P];
}
function run(F, P, secs, kw = {}, each = null) {
  Object.assign(P, kw);
  for (let i = 0, n = Math.round(secs / DT); i < n; i++) { F.step(DT, P); if (each) each(F); }
}
const grown = p => p.g.reduce((a, b) => a + b, 0) / p.nb;
const total = p => { let s = 0; for (let b = 0; b < p.nb; b++) s += p.g[b] * p.L[b]; return s; };

// ---------------------------------------------------------------- 0 flat mode = the original, bit for bit
try {
  const OLD = require(REF);
  const script = [[1, {testx: 0.5}], [5, {testvoice: 1, testfreq: 150, testlevel: 0.5, testmotion: 1}],
    [3, {testx: 0.8, testfreq: 330}], [2, {testvoice: 0, testmotion: 0}], [4, {testx: 0.3, testmotion: 1.2}],
    [3, {testx: 0.97}], [2, {testx: 0.5, testheight: 0.55, testvoice: 1, testlevel: 0.9}]];
  const play = (lib, depthon) => {
    const P = Object.assign({}, lib.DEFAULTS, {testmode: 1, testvoice: 0, testpresent: 1, testx: 0.5, depthon, needvoice: 0, floorwin: 0, gatemargin: 9});   // the original mic: any sound 9 dB over a floor learned only in silence
    const F = new lib.Forest(48000); F.reset_all(P);
    P.testdepth = 0; F.test_z = 0;                       // the original synthetic visitor stood at the near end
    const frames = [];
    for (const [secs, kw] of script) run(F, P, secs, kw, f => frames.push([f.nseg, f.plants.length, f.vx, f.mode]));
    const stride = lib.STRIDE || 8, seg = [];
    for (let i = 0; i < F.nseg; i++) for (let k = 0; k < 8; k++) seg.push(F.inst[i * stride + k]);
    return {frames, seg, plants: F.plants.map(p => [p.x, p.seed, p.nb, total(p)])};
  };
  const a = play(OLD, 0), b = play(FF, 0);
  let maxd = 0;
  for (let i = 0; i < Math.max(a.seg.length, b.seg.length); i++) maxd = Math.max(maxd, Math.abs((a.seg[i] ?? 1e9) - (b.seg[i] ?? -1e9)));
  const same = JSON.stringify(a.frames) === JSON.stringify(b.frames) && JSON.stringify(a.plants) === JSON.stringify(b.plants);
  check('0 depth off reproduces the original', same && maxd < 1e-9,
    `${a.frames.length} frames, ${a.plants.length} plants, ${a.seg.length / 8} segments, max difference ${maxd}`);
} catch (e) { check('0 depth off reproduces the original', false, 'reference core not found: ' + REF); }

// ---------------------------------------------------------------- 1 depth estimate follows distance from the camera
{
  const [F, P] = make();
  const out = [];
  for (const t of [0, 0.25, 0.5, 0.75, 1]) { run(F, P, 2.5, {testdepth: t}); out.push([t, F.vision.depth]); }
  const err = Math.max(...out.map(([t, d]) => Math.abs(t - d)));
  check('1 depth estimate is linear in distance', err < 0.03, out.map(([t, d]) => `${t}->${f3(d)}`).join('  ') + `  (max error ${f3(err)})`);
}

// ---------------------------------------------------------------- 2 crouching does not move depth; depth does not fake a crouch
{
  const rows = [];
  let ok = true;
  for (const t of [0.1, 0.5, 0.9]) {
    const [F, P] = make();
    run(F, P, 3, {testdepth: t, testheight: 1});
    const d0 = F.vision.depth, c0 = F.vision.crouch;
    run(F, P, 2, {testheight: 0.55});
    const d1 = F.vision.depth, c1 = F.vision.crouch;
    rows.push(`depth ${t}: stand crouch ${c0.toFixed(2)} -> crouched ${c1.toFixed(2)}, depth ${f3(d0)} -> ${f3(d1)}`);
    ok = ok && Math.abs(d1 - d0) < 0.02 && c0 < 0.05 && c1 > 0.6;
  }
  // walking from near to far while standing: never reads as crouching
  const [F, P] = make();
  run(F, P, 2, {testdepth: 0});
  let cmax = 0;
  run(F, P, 3, {testdepth: 1}, f => { cmax = Math.max(cmax, f.vision.crouch); });
  rows.push(`walking near -> far: max crouch ${cmax.toFixed(2)}`);
  check('2 depth and crouch are independent', ok && cmax < 0.05, rows.join(' | '));
}

// ---------------------------------------------------------------- 3 trees are planted at the participant's depth
let planted;
{
  const [F, P] = make();
  const zs = [];
  for (const [x, t] of [[0.3, 0.9], [0.7, 0.1]]) {               // testdepth 0.9 = far from camera = front of forest (depthdir 1)
    run(F, P, 2, {testvoice: 0, testpresent: 0});
    run(F, P, 2, {testx: x, testdepth: t, testpresent: 1});
    F.test_x = x; F.test_z = t;
    run(F, P, 1.5 + 4 * P.depthview, {testpresent: 1});            // the view eases to the new depth (depthview)
    run(F, P, 6, {testvoice: 1, testfreq: 200, testlevel: 0.7, testmotion: 1});
    run(F, P, 0.5, {testvoice: 0, testmotion: 0});
    zs.push([t, F.pz, F.plants.length ? F.plants[F.plants.length - 1].z : NaN]);
  }
  planted = F;
  const ok = zs.every(([t, pz, z]) => Math.abs(z - (1 - t) * P.depthworld) < 0.1) && F.plants.length >= 2;
  check('3 planting depth = participant depth', ok,
    zs.map(([t, pz, z]) => `camera distance ${t}: participant z ${f3(pz)}, tree z ${f3(z)}`).join(' | ') + `  (${F.plants.length} trees)`);
}

// ---------------------------------------------------------------- 4 scrolling and perspective never change stored trees
{
  const [F, P] = make();
  run(F, P, 2, {testdepth: 0.5});
  run(F, P, 8, {testvoice: 1, testfreq: 260, testlevel: 0.8, testmotion: 1});
  run(F, P, 0.5, {testvoice: 0, testmotion: 0});
  const snap = () => JSON.stringify(F.plants.map(p => [p.x, p.z, p.seed, Array.from(p.pts).slice(0, 40), Array.from(p.w0).slice(0, 20), Array.from(p.g)]));
  const before = snap(), seg0 = Array.from(F.inst.slice(0, F.nseg * FF.STRIDE));
  // look around without touching anything: viewport, camera depth, perspective and parallax all change
  const vx0 = F.vx, cz0 = F.cz;
  for (const [vx, cz, pe, pa] of [[0, 0, 1.4, 1.5], [F.world_w - FF.A, 2.4, 0.5, 0], [vx0 + 0.3, cz0 - 0.4, 1, 1]]) {
    F.vx = vx; F.cz = cz; P.persp = pe; P.parallax = pa; F._pack(P);
  }
  P.persp = 1; P.parallax = 1; F.vx = vx0; F.cz = cz0; F._pack(P);
  const seg1 = Array.from(F.inst.slice(0, F.nseg * FF.STRIDE));
  const back = seg0.length === seg1.length && seg0.every((v, i) => v === seg1[i]);
  check('4 views change, vegetation does not', snap() === before && back,
    `${F.plants.length} trees: stored geometry, widths and growth identical after 3 viewpoints; returning redraws ${F.nseg} segments exactly`);
}

// ---------------------------------------------------------------- 5 perspective: size, ground and parallax by depth
{
  const [F, P] = make();
  F.cz = F.pz = 1.2;
  const near = F._proj(1.2 - 0.4, P), mid = F._proj(1.2, P), far = F._proj(1.2 + 1.2, P);
  const sizeOk = near.s > 1 && Math.abs(mid.s - 1) < 1e-12 && far.s < 1;
  const groundOk = near.y0 < mid.y0 && mid.y0 === P.ground && far.y0 > mid.y0 && far.y0 < P.ground + P.eyeheight;
  const dimOk = far.bright < 1 && near.bright > 1;
  // parallax: scroll the viewport by 0.2 and see how far a near / far tree moves on screen
  const shift = pr => 0.2 * pr.sx;
  const parOk = shift(near) > shift(mid) && shift(mid) > shift(far);
  P.parallaxon = 0;
  const flatShift = [F._proj(0.7, P), F._proj(2.4, P)].map(shift);
  check('5 perspective and parallax', sizeOk && groundOk && dimOk && parOk && flatShift[0] === flatShift[1],
    `scale near/plane/far ${near.s.toFixed(2)}/${mid.s.toFixed(2)}/${far.s.toFixed(2)}; ground y ${near.y0.toFixed(3)}/${mid.y0.toFixed(3)}/${far.y0.toFixed(3)}; ` +
    `brightness ${near.bright.toFixed(2)}/${far.bright.toFixed(2)}; screen shift for a 0.2 scroll ${shift(near).toFixed(3)}/${shift(mid).toFixed(3)}/${shift(far).toFixed(3)}, parallax off ${flatShift.map(v => v.toFixed(3)).join('/')}`);
}

// ---------------------------------------------------------------- 6 erasure works in world space (x and depth)
{
  const [F, P] = make({backlayer: 0});
  const grow = (t) => {
    run(F, P, 1.5, {testpresent: 0, testvoice: 0});
    F.test_x = 0.5; F.test_z = t; run(F, P, 1.5, {testpresent: 1, testx: 0.5, testdepth: t});
    run(F, P, 12, {testvoice: 1, testfreq: 180, testlevel: 0.7, testmotion: 1});
    run(F, P, 0.3, {testvoice: 0, testmotion: 0});
  };
  grow(0.9); grow(0.1);                                        // front tree (z ~0.24) and deep tree (z ~2.16), same x
  const big = F.plants.filter(p => total(p) > 1).sort((a, b) => a.z - b.z);
  const front = big[0], deep = big[big.length - 1];
  const L0 = [total(front), total(deep)];
  // stand at the front tree's depth and move silently in place
  run(F, P, 1.5, {testpresent: 0}); F.test_z = 0.9; run(F, P, 1.5, {testpresent: 1, testdepth: 0.9});
  run(F, P, 6, {testvoice: 0, testmotion: 1.2});
  const L1 = [total(front), total(deep)];
  const ok1 = L1[0] < 0.8 * L0[0] && Math.abs(L1[1] - L0[1]) < 1e-9;
  // now walk to the deep tree's depth (silently): it retracts, the front one is not touched again on arrival
  run(F, P, 1.5, {testpresent: 0}); F.test_z = 0.1; run(F, P, 1.5, {testpresent: 1, testdepth: 0.1});
  const Lmid = total(front);
  run(F, P, 6, {testmotion: 1.2});
  const L2 = [total(front), total(deep)];
  const ok2 = L2[1] < 0.8 * L1[1] && Math.abs(L2[0] - Lmid) < 1e-9;
  // erased stays erased: going back and standing still restores nothing
  run(F, P, 3, {testmotion: 0});
  const ok3 = total(deep) <= L2[1] + 1e-12;
  check('6 depth-aware erasure', ok1 && ok2 && ok3,
    `same x, depths ${f3(front.z)} / ${f3(deep.z)}: at the front ${L0.map(f3).join('/')} -> ${L1.map(f3).join('/')}; ` +
    `at the back -> ${L2.map(f3).join('/')}; erased stays erased ${ok3}`);
}

// ---------------------------------------------------------------- 7 root connections only between genuine neighbours
{
  const links = (dz) => {
    const [F, P] = make();
    const grow = (x, t) => {
      run(F, P, 1.5, {testpresent: 0, testvoice: 0});
      F.test_x = x; F.test_z = t; run(F, P, 1.5, {testpresent: 1, testx: x, testdepth: t});
      run(F, P, 14, {testvoice: 1, testfreq: 140, testlevel: 0.75, testmotion: 1});
    };
    grow(0.35, 0.5); grow(0.65, 0.5 - dz);
    run(F, P, 10, {testvoice: 1});
    return [F.links.filter(l => l.g > 0).length, F.plants.map(p => f3(p.z)).join('/')];
  };
  const [nSame, zSame] = links(0), [nFar, zFar] = links(0.4);
  check('7 roots join neighbours in world space', nSame > 0 && nFar === 0,
    `side by side at one depth (${zSame}): ${nSame} connections; same screen overlap but ${zFar}: ${nFar}`);
}

// ---------------------------------------------------------------- 8 creation, observation, reset still work
{
  const [F, P] = make();
  run(F, P, 2, {testdepth: 0.3});
  run(F, P, 4, {testvoice: 1, testfreq: 220, testlevel: 0.6});
  const created = F.plants.length > 0 && F.mode === 'create';
  run(F, P, 1, {testvoice: 0});
  const L = F.plants.reduce((s, p) => s + total(p), 0);
  run(F, P, 5, {});
  const kept = Math.abs(F.plants.reduce((s, p) => s + total(p), 0) - L) < 1e-9 && F.mode === 'observe';
  run(F, P, 31, {testpresent: 0});
  const reset = F.plants.length === 0;
  check('8 create / observe / 30 s reset', created && kept && reset, `created ${created}, stillness keeps everything ${kept}, reset after absence ${reset}`);
}

// ---------------------------------------------------------------- 9 walking toward / away counts as movement (and stillness does not)
{
  const [F, P] = make();
  run(F, P, 3, {testdepth: 0.5});
  const still = F.vision.speed;
  let peak = 0;
  run(F, P, 1, {testdepth: 0.1, testdepthspeed: 0.4}, f => { peak = Math.max(peak, f.vision.speed); });
  check('9 depth walking is movement', still === 0 && peak > 0.3, `standing still speed ${still.toFixed(2)}, walking toward the camera peak ${peak.toFixed(2)}`);
}

// ---------------------------------------------------------------- 10 performance with a crowded deep forest
{
  const [F, P] = make();
  let i = 0;
  for (const t of [0.15, 0.4, 0.65, 0.9]) for (const x of [0.2, 0.5, 0.8]) {
    run(F, P, 1.2, {testpresent: 0, testvoice: 0}); F.test_x = x; F.test_z = t;
    run(F, P, 1.2, {testpresent: 1, testx: x, testdepth: t});
    run(F, P, 7, {testvoice: 1, testfreq: 120 + 40 * (i++ % 7), testlevel: 0.8, testmotion: 1});
  }
  run(F, P, 0.5, {testvoice: 0, testmotion: 0, testdepth: 0.9});
  const t0 = process.hrtime.bigint();
  const N = 120;
  run(F, P, N * DT, {});
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / N;
  check('10 simulation + projection time', ms < 8,
    `${F.plants.length} trees, ${F.plants.reduce((s, p) => s + p.nb, 0)} branches, ${F.nseg} segments: ${ms.toFixed(2)} ms per frame`);
}

// ---------------------------------------------------------------- 12 the view eases to a new depth; tracking stays quick
{
  const [F, P] = make();
  F.test_z = 0.2; run(F, P, 3, {testdepth: 0.2});
  const D0 = F.D, target = 1 - 0.8;                             // depthdir 1: far from the camera = front
  F.test_z = 0.8; P.testdepth = 0.8;
  run(F, P, 0.3, {}); const part = (F.D - D0) / (target - D0), trk = F.vision.depth;
  run(F, P, 6, {}); const fin = Math.abs(F.D - target);
  check('12 the view follows depth gently (depthview), the tracker does not lag', part > 0 && part < 0.4 && (trk - 0.2) / 0.6 > 3 * part && fin < 0.02,
    `a sudden jump in distance: after 0.3 s the tracker has moved ${(100 * (trk - 0.2) / 0.6).toFixed(0)} % of the way, the view has moved ${(100 * part).toFixed(0)} % of the way; after 6 s it is ${fin.toFixed(3)} from the target`);
}

// ---------------------------------------------------------------- 13 noise does not grow trees, a voice does
{
  const grown = (kind, needvoice) => {
    const [F, P] = make({needvoice, testmotion: 0});
    run(F, P, 2, {});                                            // learn the quiet room
    const au = F.audio, rng = new FF.RNG(9); let act = 0, sing = 0, n = 0;
    const loud = (sec) => {
      for (let i = 0, N = Math.round(sec / DT); i < N; i++) {
        P.testmode = 1; P.testvoice = 0;
        const m = Math.round(48000 * DT), y = new Float32Array(m);
        for (let j = 0; j < m; j++) {
          const t = (n * m + j) / 48000;
          if (kind === 'noise') y[j] = 0.15 * rng.normal(0, 1) * (0.5 + 0.5 * Math.sin(2 * Math.PI * 3 * t));            // rustling / footsteps
          else if (kind === 'clicks') y[j] = (j % 400 < 6 ? 0.6 : 0) * rng.normal(0, 1);                              // typing, tapping
          else { let v = 0; for (let k = 1; k <= 10; k++) v += Math.sin(2 * Math.PI * 200 * k * t) / k; y[j] = 0.06 * v; }  // a sung note
        }
        n++;
        const save = au.synth; au.synth = () => y; F.step(DT, P); au.synth = save;
        act += au.active ? 1 : 0; sing += au.singing ? 1 : 0;
      }
    };
    loud(4); run(F, P, 1, {});
    return {trees: F.plants.length, act: act / Math.round(4 / DT), sing: sing / Math.round(4 / DT)};
  };
  const nz = grown('noise', 1), ck = grown('clicks', 1), vo = grown('voice', 1), old = grown('noise', 0);
  check('13 only a voice grows trees: noise and clicks are heard but grow nothing', nz.trees === 0 && ck.trees === 0 && vo.trees >= 1 && nz.act > 0.3 && old.trees >= 1,
    `noise: loud ${(100 * nz.act).toFixed(0)} % of the time, voice ${(100 * nz.sing).toFixed(0)} %, ${nz.trees} trees; clicks: loud ${(100 * ck.act).toFixed(0)} %, voice ${(100 * ck.sing).toFixed(0)} %, ${ck.trees} trees; ` +
    `sung note: voice ${(100 * vo.sing).toFixed(0)} %, ${vo.trees} trees; noise with the voice check off: ${old.trees} trees`);
}

// ---------------------------------------------------------------- 14 a humming room (fan, fridge) from the start grows nothing; singing over it does
{
  const res = [];
  for (const [hum, hiss] of [[0, 0.0005], [0.003, 0.002], [0.01, 0.004], [0.03, 0.01]]) {
    const [F, P] = make({testmotion: 0});
    const au = F.audio, rng = new FF.RNG(3); let n = 0, act = 0;
    const step = sing => {
      const m = Math.round(48000 * DT), y = new Float32Array(m);
      for (let j = 0; j < m; j++) {
        const t = (n * m + j) / 48000;
        let v = hum * (Math.sin(2 * Math.PI * 120 * t) + 0.5 * Math.sin(2 * Math.PI * 240 * t)) + hiss * rng.normal(0, 1);
        if (sing) { let s = 0; for (let k = 1; k <= 10; k++) s += Math.sin(2 * Math.PI * 220 * k * t) / k; v += 0.08 * s; }
        y[j] = v;
      }
      n++; const save = au.synth; au.synth = () => y; F.step(DT, P); au.synth = save;
    };
    for (let i = 0; i < 20 / DT; i++) { step(false); act += au.active ? 1 : 0; }
    const quiet = F.plants.length;
    for (let i = 0; i < 4 / DT; i++) step(true);
    res.push({hum, quiet, act: act / (20 / DT), sung: F.plants.length, floor: au.nf});
  }
  check('14 a humming room from the start grows nothing, singing over it does', res.every(r => r.quiet === 0 && r.sung >= 1),
    res.map(r => `hum ${r.hum}: quiet 20 s -> ${r.quiet} trees (sound heard ${(100 * r.act).toFixed(0)} %, floor ${r.floor.toFixed(0)} dB), then singing -> ${r.sung}`).join('; '));
}

// ---------------------------------------------------------------- 15 raising an arm turns the view without moving; lowering it keeps the view where it was turned
{
  const res = [];
  for (const [arm, name] of [[0, 'none'], [1.5, 'right'], [-1.5, 'left']]) {
    const [F, P] = make({testmotion: 0, depthon: 1});
    run(F, P, 1.5, {testarm: 0});
    const ft = () => { const A = FF.A, u = (F.vision.foot_x - 0.5) * A; return [F.vx + A / 2 + u * Math.cos(F.yaw), F.pz - u * Math.sin(F.yaw)]; };
    const w0 = ft();
    run(F, P, 1.5, {testarm: arm});
    const yaw = F.yaw * 180 / Math.PI, w1 = ft(), moved = Math.hypot(w1[0] - w0[0], w1[1] - w0[1]);
    run(F, P, 3, {testarm: 0});
    res.push([name, yaw, moved, F.yaw * 180 / Math.PI]);
  }
  const [none, right, left] = res;
  check('15 raising an arm turns the view without moving; lowering it keeps it turned', Math.abs(none[1]) < 0.5 && right[1] > 25 && left[1] < -25 && res.every(r => r[2] < 0.02 && Math.abs(r[3] - r[1]) < 8),
    res.map(([n, y, m, after]) => `${n} arm: looking ${y.toFixed(0)} deg, feet moved ${m.toFixed(3)}, 3 s after lowering ${after.toFixed(1)} deg`).join('; '));
}

console.log(`\n${results.filter(Boolean).length}/${results.length} passed`);
process.exit(results.every(Boolean) ? 0 : 1);
