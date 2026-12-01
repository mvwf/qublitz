/* fx.js: shared helpers for animated, WebGL and canvas pages. Opt-in: nothing happens until a page calls them.
 * No dependencies. Include after outreach.js:  <script src="../shared/fx.js"></script>   (window.QFX)
 * The API is listed in the EFFECTS section of web/shared/outreach.js's header.
 *
 * Why: one requestAnimationFrame loop for the whole page, animations that stop when they are off screen or the
 * tab is hidden (laptop fans, ENGS 23 feedback G8), respect for prefers-reduced-motion, and a plain message
 * instead of a blank panel when WebGL is missing or a browser blocks canvas reads.
 */
(function (root) {
  'use strict';

  // ── Pure parts (also loaded by the Node tests) ──────────────────────────────────────────────────────────
  // Is a frame due? With a frame-rate cap (fps > 0) a callback runs at most fps times a second.
  function frameDue(now, last, fps) {
    if (!(fps > 0) || last == null) return true;
    return now - last >= 1000 / fps - 1;            // 1 ms slack so 60 Hz displays keep a 30 fps cap steady
  }
  // Seconds since the last frame, capped so a tab that was hidden (or a slow frame) does not jump the simulation.
  function frameDt(now, last, maxDt) {
    if (last == null) return 0;
    return Math.max(0, Math.min((now - last) / 1000, maxDt == null ? 0.1 : maxDt));
  }
  // How much of an image is one colour? rgba = pixel bytes (ImageData.data), step = look at every step-th pixel.
  // Colours are binned to 16 levels per channel, so faint noise (a browser's fingerprint protection) still
  // counts as the same colour. Returns { fraction, rgba: [r, g, b, a] of the commonest colour, n: pixels looked at }.
  function dominantColor(rgba, step) {
    const s = Math.max(1, step | 0), count = new Map();
    let n = 0, best = 0, bestKey = 0;
    for (let i = 0; i + 3 < rgba.length; i += 4 * s) {
      const a = rgba[i + 3];
      // fully transparent pixels are all "nothing", whatever their rgb
      const key = a < 8 ? -1 : ((rgba[i] >> 4) << 12) | ((rgba[i + 1] >> 4) << 8) | ((rgba[i + 2] >> 4) << 4) | (a >> 4);
      const c = (count.get(key) || 0) + 1; count.set(key, c); n++;
      if (c > best) { best = c; bestKey = key; }
    }
    if (!n) return { fraction: 1, rgba: [0, 0, 0, 0], n: 0 };
    const rgb = bestKey < 0 ? [0, 0, 0, 0] : [(bestKey >> 12 & 15) * 17, (bestKey >> 8 & 15) * 17, (bestKey >> 4 & 15) * 17, (bestKey & 15) * 17];
    return { fraction: best / n, rgba: rgb, n };
  }
  // Blank: at least `share` of the image is one colour (default 0.985, so a playhead or an axis line on an
  // otherwise black plot still counts as blank).
  function isBlankPixels(rgba, opts) {
    const o = opts || {}, d = dominantColor(rgba, o.step || 1);
    return d.n === 0 || d.fraction >= (o.share == null ? 0.985 : o.share);
  }

  // Loudness: the gain that brings samples to rms (default 0.2), unless the peak would pass `peak` (1.5: the limiter
  // takes the rest), never more than `max` (30). Silence (or no samples) gives 1.
  function normGain(samples, opts) {
    const o = opts || {}, n = samples ? samples.length : 0;
    let sum = 0, pk = 0;
    for (let i = 0; i < n; i++) { const v = samples[i]; if (v === v) { sum += v * v; const a = v < 0 ? -v : v; if (a > pk) pk = a; } }
    if (!n || pk < 1e-6) return 1;
    const rms = Math.sqrt(sum / n);
    return Math.max(0, Math.min((o.rms == null ? 0.2 : o.rms) / rms, (o.peak == null ? 1.5 : o.peak) / pk, o.max == null ? 30 : o.max));
  }

  if (typeof root.document === 'undefined') {
    if (typeof module !== 'undefined') module.exports = { frameDue, frameDt, dominantColor, isBlankPixels, normGain };
    return;
  }

  // ── Browser ───────────────────────────────────────────────────────────────────────────────────────────
  const doc = root.document;
  const css = doc.createElement('style');
  css.id = 'qfx-css';
  css.textContent = `
.qfx-msg{box-sizing:border-box;margin:8px 0;padding:10px 14px;border:1px solid #d08a00;border-left-width:5px;border-radius:8px;background:#fff8e6;color:#1b2a24;font:14px/1.5 Helvetica,"Helvetica Neue",Arial,sans-serif;max-width:100%}
.qfx-msg b{color:#7a4f00}.qfx-msg.qfx-over{position:absolute;inset:0;margin:0;display:flex;flex-direction:column;justify-content:center;z-index:5;overflow:auto}
.qfx-host{position:relative}`;
  (doc.head || doc.documentElement).appendChild(css);

  // prefers-reduced-motion, live
  const mq = root.matchMedia ? root.matchMedia('(prefers-reduced-motion: reduce)') : null;
  let reduced = !!(mq && mq.matches);
  const rmSubs = [];
  if (mq) {
    const on = e => { reduced = !!e.matches; rmSubs.forEach(f => { try { f(reduced); } catch (err) { /* one page handler must not break the others */ } }); };
    if (mq.addEventListener) mq.addEventListener('change', on); else if (mq.addListener) mq.addListener(on);
  }
  function onReducedMotion(fn) { if (typeof fn === 'function') rmSubs.push(fn); }

  // ── One animation loop ──────────────────────────────────────────────────────────────────────────────────
  // Each registered callback runs only while its element is on screen (IntersectionObserver), the tab is visible,
  // and it is not paused. The shared requestAnimationFrame loop stops when nothing needs a frame.
  const jobs = new Set();
  let raf = 0;
  const io = root.IntersectionObserver ? new root.IntersectionObserver(entries => {
    for (const e of entries) for (const j of jobs) if (j.el === e.target) j.visible = e.isIntersecting;
    wake();
  }, { rootMargin: '100px' }) : null;
  const active = j => !j.paused && (j.always || j.visible) && (j.inHidden || doc.visibilityState !== 'hidden');
  function tick(now) {
    raf = 0;
    let any = false;
    for (const j of jobs) {
      if (!active(j)) { j.last = null; continue; }   // resume without a jump in time
      any = true;
      if (!frameDue(now, j.lastRun, j.fps)) continue;
      const dt = frameDt(now, j.last, j.maxDt);
      j.last = now; j.lastRun = now; j.t += dt;
      try { if (j.fn(dt, j.t, now) === false) j.stop(); } catch (err) { j.stop(); setTimeout(() => { throw err; }, 0); }
    }
    if (any) raf = root.requestAnimationFrame(tick);
  }
  function wake() { if (!raf && [...jobs].some(active)) raf = root.requestAnimationFrame(tick); }
  doc.addEventListener('visibilitychange', wake);

  // animate(el, fn, opts) → handle. fn(dt, t, now) gets seconds since the last frame (capped at maxDt) and the
  // callback's own running time; returning false stops it.
  // opts: { fps (cap, e.g. 30), maxDt (s, default 0.1), always (run even off screen), inHidden (run in a hidden
  // tab, for audio-locked visuals), paused (start paused) }
  function animate(el, fn, opts) {
    const o = opts || {};
    const node = typeof el === 'string' ? doc.querySelector(el) : el;
    const j = { el: node, fn, fps: o.fps, maxDt: o.maxDt, always: !!o.always || !node || !io, inHidden: !!o.inHidden,
      paused: !!o.paused, visible: !io || !node, last: null, lastRun: null, t: 0 };
    j.stop = () => { jobs.delete(j); if (io && node && ![...jobs].some(x => x.el === node)) io.unobserve(node); };
    if (typeof fn !== 'function') return null;
    jobs.add(j);
    if (io && node) io.observe(node);
    wake();
    const h = {
      stop: j.stop,
      pause() { j.paused = true; },
      resume() { j.paused = false; wake(); },
      toggle(on) { if (on == null ? j.paused : on) h.resume(); else h.pause(); return !j.paused; },
      get running() { return jobs.has(j) && active(j); },
      get paused() { return j.paused; },
      get onScreen() { return j.visible; },
      get t() { return j.t; }, set t(v) { j.t = +v || 0; },
    };
    return h;
  }

  // ── Plain messages in place of a broken panel ────────────────────────────────────────────────────────
  // message(el, html, { over }) puts a notice before el, or over it (over: true) so the layout keeps its size.
  // Returns the notice element. Calling it again for the same el replaces the earlier notice.
  function message(el, html, opts) {
    const node = typeof el === 'string' ? doc.querySelector(el) : el;
    if (!node) return null;
    const o = opts || {};
    if (node._qfxMsg) node._qfxMsg.remove();
    const box = doc.createElement('div');
    box.className = 'qfx-msg' + (o.over ? ' qfx-over' : '');
    box.setAttribute('role', 'status');
    box.innerHTML = html;
    if (o.over) {
      const host = node.parentElement || doc.body;
      if (getComputedStyle(host).position === 'static') host.classList.add('qfx-host');
      host.append(box);
    } else node.before(box);
    node._qfxMsg = box;
    return box;
  }

  // ── WebGL ──────────────────────────────────────────────────────────────────────────────────────────────
  const glCache = {};
  // hasWebGL('webgl' | 'webgl2') → can this browser make that context? Tried once on a throwaway canvas.
  function hasWebGL(kind) {
    const k = kind === 'webgl2' ? 'webgl2' : 'webgl';
    if (k in glCache) return glCache[k];
    let ok = false;
    try {
      const c = doc.createElement('canvas');
      const gl = k === 'webgl2' ? c.getContext('webgl2') : (c.getContext('webgl') || c.getContext('experimental-webgl'));
      ok = !!gl;
      const lose = gl && gl.getExtension && gl.getExtension('WEBGL_lose_context');
      if (lose) lose.loseContext();
    } catch (e) { ok = false; }
    glCache[k] = ok;
    return ok;
  }
  // needWebGL(el, feature, opts) → true if WebGL is there. If not, shows a plain message naming the feature over
  // (or before) el and returns false, so the page can skip setting it up. opts: { kind: 'webgl2', over }
  function needWebGL(el, feature, opts) {
    const o = opts || {};
    if (hasWebGL(o.kind)) return true;
    message(el, `<b>${feature || 'This view'} needs WebGL</b>, which this browser has turned off or does not support. ` +
      'Turn on hardware acceleration in the browser settings, or open this page in an up-to-date Chrome, Edge, Firefox or Safari. ' +
      'The rest of the page still works.', { over: o.over });
    return false;
  }
  // a context was lost after it worked (driver reset, too many contexts): say so instead of freezing
  function watchWebGL(canvas, feature) {
    const node = typeof canvas === 'string' ? doc.querySelector(canvas) : canvas;
    if (!node) return;
    node.addEventListener('webglcontextlost', () => message(node, `<b>${feature || 'This view'} stopped drawing</b> because the browser reset its graphics. Reload the page to bring it back.`, { over: true }));
  }

  // ── Blank canvas ───────────────────────────────────────────────────────────────────────────────────────
  // isBlankCanvas(canvas, opts) → true when nearly every pixel is one colour (or the pixels cannot be read).
  // 2-D canvases are read directly. A WebGL canvas is copied onto a small 2-D canvas first (set
  // preserveDrawingBuffer, or call this right after drawing in the same frame). opts: { share, size (px, 96) }
  function isBlankCanvas(canvas, opts) {
    const node = typeof canvas === 'string' ? doc.querySelector(canvas) : canvas;
    if (!node || !node.width || !node.height) return true;
    const o = opts || {}, size = o.size || 96;
    try {
      const w = Math.min(size, node.width), h = Math.min(size, node.height);
      const c = doc.createElement('canvas'); c.width = w; c.height = h;
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(node, 0, 0, w, h);
      return isBlankPixels(g.getImageData(0, 0, w, h).data, o);
    } catch (e) { return true; }      // a tainted or blocked read is as good as blank: the page cannot check it
  }
  // checkCanvas(canvas, feature, opts) → true if it has a picture. If blank, shows a plain message that names the
  // feature and the likely cause (a browser blocking canvas or audio reads) and returns false.
  // Call it once the page expects a picture, e.g. a second after a recording has been analysed.
  // opts: { share, size, over, why (html replacing the default explanation) }
  function checkCanvas(canvas, feature, opts) {
    const o = opts || {};
    if (!isBlankCanvas(canvas, o)) {
      const node = typeof canvas === 'string' ? doc.querySelector(canvas) : canvas;
      if (node && node._qfxMsg) { node._qfxMsg.remove(); node._qfxMsg = null; }
      return true;
    }
    message(canvas, `<b>${feature || 'This plot'} came out blank.</b> ` + (o.why ||
      'Some browsers block pages from reading canvas or audio data as an anti-tracking measure (Brave Shields, LibreWolf, ' +
      'Firefox with resist fingerprinting). Allow this site in the shield or privacy settings and reload, or try another browser.'), { over: o.over });
    return false;
  }

  // ── Play buttons (class ql-play, styled by outreach.js and retro.js) ────────────────────────────────────
  function setPlaying(btn, on, labels) {
    const b = typeof btn === 'string' ? doc.querySelector(btn) : btn;
    if (!b) return;
    const L = labels || {};
    b.textContent = on ? (L.pause || '⏸ Pause') : (L.play || '▶ Play');
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.classList.toggle('ql-playing', !!on);
  }

  // ── Audio output: normalise, then limit ──────────────────────────────────────────────────────────────
  // Every source goes into .input; loudness is set once per sound with level(samples), and the limiter keeps a
  // harsh setting from clipping.
  function audioOut(ctx, opts) {
    const o = opts || {};
    const norm = ctx.createGain(), limiter = ctx.createDynamicsCompressor(), volume = ctx.createGain();
    const set = (param, v) => { if (param && typeof v === 'number') { try { param.setValueAtTime(v, ctx.currentTime); } catch (e) { param.value = v; } } };
    set(limiter.threshold, o.threshold == null ? -6 : o.threshold); set(limiter.knee, 0); set(limiter.ratio, o.ratio == null ? 20 : o.ratio);
    set(limiter.attack, 0.003); set(limiter.release, 0.1);
    set(volume.gain, o.volume == null ? 1 : o.volume);
    norm.connect(limiter); limiter.connect(volume); volume.connect(o.destination || ctx.destination);
    return {
      input: norm, norm, limiter, volume,
      setVolume(v) { volume.gain.setTargetAtTime(Math.max(0, +v || 0), ctx.currentTime, 0.02); },
      level(samples, lo) { const g = normGain(samples, lo); norm.gain.setTargetAtTime(g, ctx.currentTime, 0.01); return g; },
      disconnect() { try { norm.disconnect(); limiter.disconnect(); volume.disconnect(); } catch (e) { /* already */ } },
    };
  }
  // Scale samples (a Float32Array, or every channel of an AudioBuffer) in place to the normGain loudness.
  function normalize(x, opts) {
    if (!x) return 1;
    if (typeof x.getChannelData === 'function') {
      const chans = []; for (let c = 0; c < x.numberOfChannels; c++) chans.push(x.getChannelData(c));
      let g = Infinity; for (const ch of chans) g = Math.min(g, normGain(ch, opts));
      if (!isFinite(g)) g = 1;
      if (g !== 1) for (const ch of chans) for (let i = 0; i < ch.length; i++) ch[i] *= g;
      return g;
    }
    const g = normGain(x, opts);
    if (g !== 1) for (let i = 0; i < x.length; i++) x[i] *= g;
    return g;
  }

  root.QFX = {
    animate, onReducedMotion, get reducedMotion() { return reduced; },
    hasWebGL, needWebGL, watchWebGL, isBlankCanvas, checkCanvas, message,
    setPlaying, audioOut, normGain, normalize,
    _pure: { frameDue, frameDt, dominantColor, isBlankPixels, normGain },
  };
})(typeof window !== 'undefined' ? window : globalThis);
