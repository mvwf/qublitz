// Checks web/qublitz/sonify-engine.js against the Python original.
// Reference data: sonify-reference.json, written by scripts/make_sonify_reference.py.
// Usage: node web/qublitz/tests/sonify-engine.test.js
'use strict';
const fs = require('fs');
const path = require('path');
const S = require('../sonify-engine.js');

const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'sonify-reference.json'), 'utf8'));
let failures = 0;
function check(label, ok, detail) {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  ' + detail : ''}`);
  if (!ok) failures++;
}
// Largest error over two arrays, relative to `scale` (the array's own peak by default).
function err(got, want, scale) {
  if (got.length !== want.length) return Infinity;
  const s = scale ?? Math.max(...want.map(Math.abs), 1e-300);
  let e = 0;
  for (let i = 0; i < want.length; i++) e = Math.max(e, Math.abs(got[i] - want[i]) / s);
  return e;
}

check('sample rate', S.DEFAULT_SR === ref.sr, `${S.DEFAULT_SR}`);
for (const c of ref.rows) {
  const t = S.timeAxis(c.cols, 0, c.duration);
  const mod = S.modulate(c.env, t, c.f);
  const audio = S.generateAudio(c.env, t, c.f, c.duration);
  const e = Math.max(err(t, c.t), err(mod, c.mod), err(S.rfftMag(mod), c.mag),
    err(S.rfftFreq(c.cols, c.duration / c.cols), c.freqs));
  // The audio is float32 in both, so compare at float32 precision.
  const ea = audio.length === c.audio_len ? err(audio.filter((_, i) => i % ref.audio_stride === 0), c.audio, 1) : Infinity;
  check(`row of ${c.cols} columns, ${c.duration} s at ${c.f} Hz`, e < 1e-11 && ea < 1e-6,
    `signal/FFT error ${e.toExponential(1)}, audio error ${ea.toExponential(1)}`);
}
for (const c of ref.images) {
  // Same input formula as scripts/make_sonify_reference.py.
  const audio = Float64Array.from({ length: c.n }, (_, i) =>
    c.n === 300 ? 0.3 : Math.sin(i * 0.013) * Math.exp(-i / c.n) + 0.05 * Math.sin(i * i * 0.0007));
  const img = S.audioToImage(audio);
  let same = true;
  for (let r = 1; r < img.rows && same; r++) for (let i = 0; i < img.cols; i++) if (img.data[r * img.cols + i] !== img.data[i]) { same = false; break; }
  const row = img.data.subarray(0, img.cols).filter((_, i) => i % ref.image_stride === 0);
  const e = img.rows === c.shape[0] && img.cols === c.shape[1] ? err(row, c.row, 1) : Infinity;
  check(`sound to image, ${c.n} samples`, e < 1e-9 && same === c.rows_equal, `${img.rows}×${img.cols}, error ${e.toExponential(1)}`);
}

// WAV round trip: toWav writes 16-bit PCM, parseWav reads it back like soundfile.
const tone = Float32Array.from({ length: 1000 }, (_, i) => Math.sin(i / 10) * 0.8);
const back = S.parseWav(S.toWav(tone, 22050));
check('WAV write/read round trip', back.sampleRate === 22050 && err(back.samples, tone, 1) < 1 / 16000,
  `max error ${err(back.samples, tone, 1).toExponential(1)}`);

// rowSpectrum: the plotted spectrum of e(t)·cos(2πft) peaks at the carrier even when the image has too few columns
// to sample it. An 800-column row over 4 s has 200 samples per second, so an rfft over the columns puts a 130.81 Hz
// carrier at 200 − 130.81 = 69.19 Hz (the ENGS 23 report). The bins are 1/duration = 0.25 Hz apart.
const argmax = a => { let k = 0; for (let j = 1; j < a.length; j++) if (a[j] > a[k]) k = j; return k; };
{
  const cols = 800, dur = 4, f = 130.81, env = new Float64Array(cols).fill(0.5);
  const cold = S.rfftFreq(cols, dur / cols)[argmax(S.rfftMag(S.modulate(env, S.timeAxis(cols, 0, dur), f)))];
  const sp = S.rowSpectrum(env, dur, f), peak = sp.freq[argmax(sp.mag)];
  check('rowSpectrum: 130.81 Hz on 800 columns over 4 s peaks at the carrier', Math.abs(peak - f) <= 0.125 && Math.abs(cold - 69.19) <= 0.125,
    `peak ${peak} Hz (one sample per column gives ${cold} Hz)`);
  check('rowSpectrum: bins stay 1/duration apart', Math.abs(sp.freq[1] - 1 / dur) < 1e-12, `${sp.freq[1]} Hz`);
}
{
  // A carrier on a bin with a constant envelope a: |rfft| over the columns is a·cols/2, and rowSpectrum keeps that scale.
  const cols = 674, dur = 4, f = 130, a = 0.6, sp = S.rowSpectrum(new Float64Array(cols).fill(a), dur, f);
  const k = argmax(sp.mag), want = a * cols / 2;
  check('rowSpectrum: peak height matches an rfft over the columns', sp.freq[k] === f && Math.abs(sp.mag[k] - want) / want < 0.01,
    `${sp.mag[k].toFixed(2)} vs ${want.toFixed(2)}`);
}
{
  // Sidebands: e(t) = 0.5 + 0.3·cos(2π·10 t) on a well sampled row puts side peaks at f ± 10 Hz, each (0.3/2)/0.5 = 0.3
  // of the carrier height, and f = 0 gives back the plain rfft over the columns.
  const cols = 4000, dur = 2, f = 440, t = S.timeAxis(cols, 0, dur);
  const env = Float64Array.from(t, x => 0.5 + 0.3 * Math.cos(2 * Math.PI * 10 * x));
  const sp = S.rowSpectrum(env, dur, f), at = hz => sp.mag[Math.round(hz * dur)];
  const ratio = at(f + 10) / at(f), ratioLo = at(f - 10) / at(f);
  check('rowSpectrum: side peaks at f ± 10 Hz, 0.3 of the carrier', Math.abs(ratio - 0.3) < 0.01 && Math.abs(ratioLo - 0.3) < 0.01,
    `${ratioLo.toFixed(3)}, ${ratio.toFixed(3)}`);
  const z = S.rowSpectrum(env, dur, 0);
  check('rowSpectrum: f = 0 is the rfft over the columns', err(z.mag, S.rfftMag(env)) < 1e-12 && z.n === cols);
}
{
  // A uniform row at 65.41 Hz over 4 s is 261.64 cycles, not a whole number. Unwindowed, the plotted spectrum leaks
  // about 4 % of its power more than 1 Hz from the carrier, a skirt that looks like side peaks. The page's Hann window
  // leaves almost none, and keeps a steady tone's height.
  const env = new Float64Array(800).fill(0.8), far = sp => { let a = 0, t = 0; sp.mag.forEach((m, k) => { t += m * m; if (Math.abs(sp.freq[k] - 65.41) > 1) a += m * m; }); return a / t; };
  const raw = S.rowSpectrum(env, 4, 65.41), han = S.rowSpectrum(env, 4, 65.41, { window: 'hann' });
  check('rowSpectrum: a Hann window removes the leakage skirt of a uniform row', far(raw) > 0.03 && far(han) < 1e-4, `${(100 * far(raw)).toFixed(2)} % vs ${(100 * far(han)).toFixed(4)} %`);
  const on = S.rowSpectrum(new Float64Array(674).fill(0.6), 4, 130, { window: 'hann' });
  check('rowSpectrum: the Hann window keeps an on-bin tone\'s height', Math.abs(Math.max(...on.mag) - 0.6 * 674 / 2) / (0.6 * 674 / 2) < 0.01);
}

console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed');
process.exit(failures ? 1 : 0);
