// Checks the circular-membrane math in web/courses/engs23/drum-engine.js (the Drum Head page).
// Usage: node web/courses/engs23/tests/drum-engine.test.js
'use strict';
const D = require('../drum-engine.js');

let failures = 0;
function check(label, ok, detail) {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  ' + detail : ''}`);
  if (!ok) failures++;
}
const close = (a, b, tol) => Math.abs(a - b) <= tol;

// ---- Bessel values (Abramowitz & Stegun, Table 9.1; J_10(30) checked by Miller's backward recurrence) ----
{
  const ref = [[0, 1, 0.765197686557967], [1, 1, 0.440050585744934], [0, 10, -0.245935764451348],
    [1, 10, 0.043472746168862], [5, 10, -0.234061528186794], [2, 5, 0.046565116277752], [10, 30, -0.129876893998589]];
  let worst = 0;
  for (const [n, x, v] of ref) worst = Math.max(worst, Math.abs(D.besselJ(n, x) - v));
  check('J_n(x) matches tabulated values', worst < 1e-12, `max error ${worst.toExponential(1)}`);
  check('J_{-1}(x) = −J_1(x)', close(D.besselJ(-1, 2.3), -D.besselJ(1, 2.3), 1e-14));
}

// ---- zeros k_mn (A&S Table 9.5; Boas §6 Problem 2 asks for these) ----
{
  const ref = {
    0: [2.404825557695773, 5.520078110286311, 8.653727912911012, 11.79153443901428],
    1: [3.831705970207512, 7.015586669815619, 10.17346813506272, 13.32369193631422],
    2: [5.135622301840683, 8.417244140399865, 11.61984117214906, 14.79595178235126],
    3: [6.380161895923984, 9.761023129981670, 13.01520072169843, 16.22346616031877],
    4: [7.588342434503805, 11.06470948850119, 14.37253667161759, 17.61596604980483],
    5: [8.771483815959954, 12.33860419746694, 15.70017407971167, 18.98013387517992],
  };
  let worst = 0;
  for (const n in ref) D.besselZeros(+n, 4).forEach((z, i) => { worst = Math.max(worst, Math.abs(z - ref[n][i])); });
  check('first four zeros of J_0 … J_5', worst < 1e-12, `max error ${worst.toExponential(1)}`);
  const z8 = D.besselZeros(8, 1)[0];
  check('first zero of J_8 (no zero skipped at high order)', close(z8, 12.225092264004655, 1e-11), z8.toFixed(12));
}

const modes = D.buildModes(6, 5);

// ---- Problem 2: the first six frequencies as multiples of the fundamental ----
{
  const first = modes.slice(0, 6).map(m => m.ratio);
  const j = [2.404825557695773, 3.831705970207512, 5.135622301840683, 5.520078110286311, 6.380161895923984, 7.015586669815619];
  const ref = j.map(k => k / j[0]);
  check('ν_mn/ν_10 for the six lowest modes', first.every((r, i) => close(r, ref[i], 1e-9)), first.map(r => r.toFixed(4)).join(', '));
  check('lowest six modes are (1,0) (1,1) (1,2) (2,0) (1,3) (2,1)',
    modes.slice(0, 6).map(m => `${m.m}${m.n}`).join(' ') === '10 11 12 20 13 21');
  check('no overtone is an integer multiple of the fundamental',
    modes.slice(1).every(m => Math.abs(m.ratio - Math.round(m.ratio)) > 1e-3));
}

// ---- the label (m, n) matches the shape: n nodal diameters and m − 1 nodal circles inside the rim ----
// (The page's mode tiles draw mode (m, n) from its own radial table and cos nθ, so this pins down their labels.)
{
  const bad = [];
  for (const md of modes.filter(q => q.n <= 4 && q.m <= 4)) {
    // nodal circles: sign changes of J_n(kρ) for 0 < ρ < 1 (the rim zero at ρ = 1 is not counted)
    let circles = 0, prev = 0;
    for (let i = 1; i < D.RTAB; i++) {
      const v = md.tab[i]; if (Math.abs(v) < 1e-9) continue;
      const s = Math.sign(v); if (prev && s !== prev) circles++; prev = s;
    }
    // nodal diameters: cos nθ changes sign 2n times around the circle, once per half-diameter
    let flips = 0, p = 0;
    for (let j = 0; j < 3600; j++) {
      const s = Math.sign(Math.cos(md.n * 2 * Math.PI * (j + 0.5) / 3600)); if (p && s !== p) flips++; p = s;
    }
    if (Math.sign(Math.cos(md.n * 2 * Math.PI * 0.5 / 3600)) !== p) flips++;   // wrap around θ = 2π
    if (circles !== md.m - 1 || flips / 2 !== md.n) bad.push(`(${md.m},${md.n}): ${circles} circles, ${flips / 2} diameters`);
  }
  check('every tile mode (m ≤ 4, n ≤ 4) has n nodal diameters and m − 1 nodal circles', bad.length === 0, bad.join('; '));
}

// ---- each mode solves the Helmholtz equation (6.3) and vanishes on the rim ----
{
  let worst = 0, rim = 0;
  const h = 2e-4;
  for (const md of modes.filter(m => m.k < 12)) {
    const F = (x, y) => D.besselJ(md.n, md.k * Math.hypot(x, y)) * Math.cos(md.n * Math.atan2(y, x));
    for (const [x, y] of [[0.31, 0.12], [-0.2, 0.45], [0.05, -0.6]]) {
      const lap = (F(x + h, y) + F(x - h, y) + F(x, y + h) + F(x, y - h) - 4 * F(x, y)) / (h * h);
      worst = Math.max(worst, Math.abs(lap + md.k * md.k * F(x, y)));
    }
    rim = Math.max(rim, Math.abs(D.besselJ(md.n, md.k)));
  }
  check('∇²F + K²F = 0 inside the disk (5-point stencil, K²F up to ~70)', worst < 1e-4, `residual ${worst.toExponential(1)}`);
  check('F = 0 on r = a (clamped rim)', rim < 1e-13);
}

// ---- normal modes are orthogonal with weight r, and the norm is J_{n+1}(k)²/2 ----
{
  const { x, w } = D.gaussLegendre(80);
  let worstOff = 0, worstNorm = 0;
  for (const p of modes) for (const q of modes) {
    if (p.n !== q.n || q.index < p.index) continue;
    let s = 0;
    for (let i = 0; i < x.length; i++) s += D.besselJ(p.n, p.k * x[i]) * D.besselJ(q.n, q.k * x[i]) * x[i] * w[i];
    if (p === q) worstNorm = Math.max(worstNorm, Math.abs(s - p.normR));
    else worstOff = Math.max(worstOff, Math.abs(s));
  }
  check('∫ J_n(k_m ρ) J_n(k_m′ ρ) ρ dρ = 0 for m ≠ m′', worstOff < 1e-12, worstOff.toExponential(1));
  check('∫ J_n(kρ)² ρ dρ = J_{n+1}(k)²/2', worstNorm < 1e-12, worstNorm.toExponential(1));
}

// ---- projection recovers a pure mode, and the table lookup matches J_n ----
{
  const md = modes.find(m => m.m === 2 && m.n === 1);
  const coef = D.project(modes, (r, th) => D.besselJ(1, md.k * r) * (0.7 * Math.cos(th) - 0.3 * Math.sin(th)));
  let off = 0;
  coef.forEach(([c, s], i) => { if (i !== md.index) off = Math.max(off, Math.abs(c), Math.abs(s)); });
  check('projecting J_1(k_21 r)(0.7 cos θ − 0.3 sin θ) gives back 0.7 and −0.3',
    close(coef[md.index][0], 0.7, 1e-10) && close(coef[md.index][1], -0.3, 1e-10) && off < 1e-10);
  let worst = 0;
  for (const m of modes) for (const r of [0.1234, 0.5, 0.777, 0.999]) worst = Math.max(worst, Math.abs(D.radial(m, r) - D.besselJ(m.n, m.k * r)));
  check('radial table interpolation error', worst < 2e-4, worst.toExponential(1));
}

// ---- the series solution obeys the initial conditions ----
{
  const big = D.buildModes(12, 10), w = 0.15;
  const f = D.mallet(0.4, 0.8, w);
  const press = D.strike(big, 0.4, 0.8, w, 'press');
  let worst = 0;
  for (const [r, th] of [[0.4, 0.8], [0.2, 2], [0.6, -1], [0.0, 0]]) worst = Math.max(worst, Math.abs(D.displacement(big, press, r, th, 0) - f(r, th)));
  check('pressed head starts in the mallet\'s shape (truncated series, 143 modes)', worst < 5e-3, worst.toExponential(1));

  const hit = D.strike(big, 0.4, 0.8, w, 'strike');
  const dt = 1e-5;
  let flat = 0, vel = 0;
  for (const [r, th] of [[0.4, 0.8], [0.2, 2], [0.6, -1]]) {
    flat = Math.max(flat, Math.abs(D.displacement(big, hit, r, th, 0)));
    const v = (D.displacement(big, hit, r, th, dt) - D.displacement(big, hit, r, th, -dt)) / (2 * dt);
    vel = Math.max(vel, Math.abs(v - f(r, th)));
  }
  check('struck head starts flat', flat < 1e-15);
  check('struck head starts with the mallet\'s velocity', vel < 5e-3, vel.toExponential(1));
}

// ---- the solution is periodic only for a pure mode: z(t + T_mn) = z(t) ----
{
  const md = modes.find(m => m.m === 1 && m.n === 2), st = D.emptyState(modes);
  st[md.index].Ac = 1;
  const T = 1 / md.ratio;
  check('pure mode (1,2) repeats after 1/ν_12',
    close(D.displacement(modes, st, 0.5, 0.3, 0.37 + T), D.displacement(modes, st, 0.5, 0.3, 0.37), 1e-12));
}

// ---- (1,0) + (1,1) is quasi-periodic: the page's "Hear two modes" buttons and the "Does it ever repeat?" step ----
{
  const r = modes.find(m => m.m === 1 && m.n === 1).ratio;        // k_11/k_10 = 1.59334…
  // The sum cos(2πt) + cos(2πrt) is back at its t = 0 value at t = p T_10 only if p·r is a whole number.
  // Within 100 fundamental periods the (1,1) crest misses every grid line by at least 0.006 of a cycle, and the
  // closest approaches are the fractions the page lists: 3/2, 8/5, 43/27, 51/32, 94/59.
  let miss = 1, record = [], best = 1;
  for (let p = 1; p <= 100; p++) {
    const d = Math.abs(p * r - Math.round(p * r)); miss = Math.min(miss, d);
    if (d < best) { best = d; record.push(`${Math.round(p * r)}/${p}`); }
  }
  check('(1,1) never re-aligns with the T_10 grid in 100 periods (closest miss ≥ 0.006 cycle)', miss > 0.006, `min miss ${miss.toFixed(4)} cycles`);
  check('best fractions for k_11/k_10 are 2/1, 3/2, 8/5, 43/27, 51/32, 94/59 …', record.slice(0, 6).join(' ') === '2/1 3/2 8/5 43/27 51/32 94/59', record.join(' '));
  const two = t => Math.cos(2 * Math.PI * t) + Math.cos(2 * Math.PI * 2 * t);
  check('retuned to 1 : 2 the pair repeats exactly every T_10', [1, 2, 3, 7].every(p => close(two(p + 0.37), two(0.37), 1e-12)));
  // the engine's two-mode displacement agrees: no integer time within 100 T_10 returns the head to its start
  const st = D.emptyState(modes); st[0].Ac = 1; st[modes.find(m => m.m === 1 && m.n === 1).index].Ac = 1;
  const z0 = D.displacement(modes, st, 0.5, 0.3, 0);
  let back = 1e9; for (let p = 1; p <= 100; p++) back = Math.min(back, Math.abs(D.displacement(modes, st, 0.5, 0.3, p) - z0));
  check('two-mode head (1,0)+(1,1) is not back in place at any whole T_10 up to 100', back > 1e-4, back.toExponential(2));
}

// ---- physical frequency ----
{
  const md = modes[0], f = D.frequencyHz(md, 0.25, 4000, 0.25);
  check('ν_10 = k_10 √(T/σ) / (2πa)', close(f, 2.404825557695773 * Math.sqrt(16000) / (2 * Math.PI * 0.25), 1e-9), f.toFixed(3) + ' Hz');
}

// ---- numbers quoted in drum-head.html's challenges, takeaways and Learn more (ENGS 23 wave 3) ----
{
  const page = D.buildModes(23, 9).filter(md => md.ratio <= 12 + 1e-9), at = (m, n) => page.find(md => md.m === m && md.n === n);
  check('(2,0) nodal circle at r/a = k10/k20 = 0.436', at(1, 0).k / at(2, 0).k > 0.4355 && at(1, 0).k / at(2, 0).k < 0.4365, (at(1, 0).k / at(2, 0).k).toFixed(4));
  const n0 = rho => { const st = D.strike(page, rho, 0.5, 0.08, 'strike'), E = page.map((md, i) => D.modeEnergy(md, st[i]));
    const tot = E.reduce((x, y) => x + y, 0); return E.reduce((s, e, i) => s + (page[i].n === 0 ? e : 0), 0) / tot; };
  const sh = [0, 0.04, 0.55, 0.8].map(n0);
  check('n = 0 share of a 0.08 a strike: 100 %, 89 %, 8.3 %, 5.7 % at r = 0, 0.04, 0.55, 0.8 a',
    close(sh[0], 1, 1e-6) && close(sh[1], 0.889, 0.005) && close(sh[2], 0.083, 0.005) && close(sh[3], 0.057, 0.005), sh.map(x => (100 * x).toFixed(1) + ' %').join(', '));
  const r0 = [2, 3, 4].map(m => at(m, 0).ratio);
  check('centre-pickup partials 2.295, 3.598, 4.903 ν10', close(r0[0], 2.295, 5e-4) && close(r0[1], 3.598, 5e-4) && close(r0[2], 4.903, 5e-4), r0.map(x => x.toFixed(4)).join(', '));
}

// ---- page layout: the round pictures never get a negative radius ----
// (Drum Head, js_error in the 2026-11-24 digest: a canvas laid out at no width, e.g. a window squeezed to nothing, gave the
// tiles and the top view a negative circle radius, and canvas arc() throws on that.)
{
  const ok = [0, 1, 20, 61, 62, 250, 600].every(w => { const t = D.tileLayout(w, 380, 4, 5), q = D.topSquare(w, 380);
    return t.S >= 1 && t.S / 2 - 0.5 >= 0 && q.S >= 1 && q.S / 2 >= 0 && isFinite(t.cw) && isFinite(q.x0); });
  check('tiles and top view keep a radius of at least 0 at any canvas width, down to 0 px', ok);
  const t = D.tileLayout(560, 380, 4, 5), q = D.topSquare(560, 380);
  check('at a normal width the layout is unchanged (tiles 38.6 px, top view 352 px)', close(t.S, Math.min((560 - 34 - 24) / 4, (380 - 22 - 30) / 5 - 27), 1e-9) && q.S === 352 && q.x0 === 104, `${t.S.toFixed(1)} ${q.S}`);
}

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1); }
console.log('\nall drum engine checks passed');
