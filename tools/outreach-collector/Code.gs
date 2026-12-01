/* Code.gs: the outreach collector, a Google Apps Script web app bound to a Google Sheet you own.
 *
 *   POST  (from web/shared/outreach.js)   { v: 1, events: [...] }  or  { v: 1, quiz: {...} }
 *         Rows go to two tabs: events and quiz. No free text is accepted or stored, so no visitor can hand over
 *         personal information; any text fields are dropped here. The
 *         old `feedback` tab (from earlier versions) is only ever emptied, by purgeOld (see RETAIN_DAYS).
 *         Everything is validated and capped again here; the browser is not trusted.
 *   GET   ?summary=1[&days=90][&from=YYYY-MM-DD&to=YYYY-MM-DD][&code=SCIFAIR26]   aggregate counts as JSON for
 *         web/outreach/dashboard.html. from/to replace days; code keeps only that outreach session.
 *
 * Setup: tools/outreach-collector/README.md. The pure functions at the bottom (cleanEventRow, summarize) are
 * also loaded by web/shared/tests/outreach.test.js in Node.
 */
var TABS = {
  // New columns only ever go at the END, so older rows and the summary's column numbers stay valid.
  // gv = page version ('<files last changed>+<site commit>'); extra = the game's own fields as JSON.
  events:   ['received', 'day', 'game', 'event', 'level', 'value', 'stars', 'dur_s', 'code', 'device', 'gv', 'extra'],
  quiz:     ['received', 'day', 'game', 'code', 'device', 'score', 'n', 'fun', 'learned', 'answers', 'source', 'gv'],
  // code designs for ErrorSweeper's frontier board: a mission id, numbers and a compact layout string, never free text
  designs:  ['received', 'day', 'mission', 'family', 'n', 'k', 'd', 'd_exact', 'score', 'spec', 'gv'],
  // concept maps students chose to share: links between ids from a fixed vocabulary, never free text
  maps:     ['received', 'day', 'depth', 'device', 'n', 'edges', 'code', 'gv'],
  feedback: ['received', 'day', 'game', 'code', 'learned_text', 'confusing_text'],
};
var MAX_BODY = 20000, MAX_EVENTS = 60, CACHE_S = 300, MAX_DESIGNS = 3, DESIGN_CACHE_S = 120, BOARD_TOP = 25;
var RE_MISSION = /^[a-z0-9-]{1,32}$/, RE_SPEC = /^[0-9A-Za-z.,;:|+=-]{1,2000}$/;
// The Concept Map vocabulary (web/learning/concepts.js): the only ids and relations a stored map may contain.
// Keep in step with that file; web/shared/tests/outreach.test.js fails if the lists differ.
var CONCEPT_IDS = ['mode', 'frequency', 'resonance', 'fourier', 'spectrogram', 'doppler', 'quantization', 'energy-level', 'photon',
  'spectral-line', 'schrodinger', 'qubit', 'superposition', 'bloch-sphere', 'measurement', 'gate', 'phase', 'rabi', 'detuning', 'pi-pulse',
  't1', 't2', 'decoherence', 'ramsey', 'superconductivity', 'josephson', 'transmon', 'anharmonicity', 'resonator', 'quality-factor',
  'dilution-fridge', 'thermal-noise', 'attenuator', 'dispersive-readout', 'entanglement', 'no-cloning', 'parity-check', 'syndrome',
  'logical-qubit', 'code-distance', 'decoder', 'threshold', 'harmonic-oscillator', 'cat-state', 'gkp'];
var RELATION_IDS = ['related', 'causes', 'part-of', 'measured-by', 'example-of', 'limits', 'enables'];
var MAX_MAP_EDGES = 80, MAP_TOP = 40, RE_DEPTH = /^(curious|student|engineer|researcher)$/;

function doPost(e) {
  try {
    var body = e && e.postData && e.postData.contents;
    if (!body || body.length > MAX_BODY) return text_('too big');
    var msg = JSON.parse(body);
    if (!msg || msg.v !== 1) return text_('bad version');
    var now = new Date(), lock = LockService.getScriptLock();
    lock.waitLock(10000);
    try {
      if (Array.isArray(msg.events)) {
        var rows = [];
        msg.events.slice(0, MAX_EVENTS).forEach(function (ev) { var r = cleanEventRow(ev, now); if (r) rows.push(r); });
        if (rows.length) append_('events', rows);
      }
      if (msg.quiz) {
        var q = cleanQuizRows(msg.quiz, now);
        if (q) append_('quiz', [q.quiz]);
      }
      if (msg.map) {
        var mr = cleanMapRow_(msg.map, now);
        if (mr) append_('maps', [mr]);
      }
      if (msg.design) {
        var drows = [];
        (Array.isArray(msg.design) ? msg.design : [msg.design]).slice(0, MAX_DESIGNS).forEach(function (d) { var r = cleanDesignRow_(d, now); if (r) drows.push(r); });
        if (drows.length) append_('designs', drows);
      }
    } finally { lock.releaseLock(); }
    // Every cached summary key carries this version, so bumping it makes all of them stale at once
    // (removing 'summary' never matched, because the keys include the period).
    CacheService.getScriptCache().put('ver', String(now.getTime()), 21600);
    return text_('ok');
  } catch (err) { return text_('error'); }
}

function doGet(e) {
  var p = (e && e.parameter) || {};
  var days = Math.max(1, Math.min(730, parseInt(p.days || '90', 10) || 90));
  if (p.maps) {   // the combined map: pair counts only, never a single student's map
    var mc = CacheService.getScriptCache(), mkey = 'maps:' + (mc.get('ver') || '0'), mhit = mc.get(mkey);
    if (mhit) return json_(mhit);
    var mout = JSON.stringify(mapBoard_(read_('maps'), { dev: p.dev === '1' }));
    try { mc.put(mkey, mout, CACHE_S); } catch (err) { /* too big to cache */ }
    return json_(mout);
  }
  if (p.designs) {
    var mission = RE_MISSION.test(p.mission || '') ? p.mission : '', dev = p.dev === '1';
    if (!mission) return json_(JSON.stringify({ mission: '', generated: new Date().toISOString(), designs: [] }));
    var dc = CacheService.getScriptCache(), dkey = ['designs', mission, dev ? '1' : ''].join('|') + ':' + (dc.get('ver') || '0'), dhit = dc.get(dkey);
    if (dhit) return json_(dhit);
    var dout = JSON.stringify({ mission: mission, generated: new Date().toISOString(), designs: frontier_(read_('designs'), mission, { dev: dev }) });
    if (dout.length < 90000) dc.put(dkey, dout, DESIGN_CACHE_S);
    return json_(dout);
  }
  if (!p.summary) return text_('outreach collector: ok');
  var opts = { from: RE_DAY.test(p.from || '') ? p.from : '', to: RE_DAY.test(p.to || '') ? p.to : '', code: RE_CODE.test(p.code || '') ? p.code : '', dev: p.dev === '1' ? '1' : '' };
  var cache = CacheService.getScriptCache();
  var key = ['summary' + days, opts.from, opts.to, opts.code, opts.dev].join('|') + ':' + (cache.get('ver') || '0'), hit = cache.get(key);
  if (hit) return json_(hit);
  var out = JSON.stringify(summarize(read_('events'), read_('quiz'), [], days, new Date(), opts, read_('designs'), read_('maps')));
  if (out.length < 90000) cache.put(key, out, CACHE_S);
  return json_(out);
}

function sheet_(name) {
  var ss = SpreadsheetApp.getActiveSpreadsheet(), sh = ss.getSheetByName(name);
  if (!sh) { sh = ss.insertSheet(name); sh.appendRow(TABS[name]); sh.setFrozenRows(1); }
  return sh;
}
function append_(name, rows) { var sh = sheet_(name); sh.getRange(sh.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows); }
function read_(name) { var sh = sheet_(name), n = sh.getLastRow(); return n < 2 ? [] : sh.getRange(2, 1, n - 1, TABS[name].length).getValues(); }
function text_(s) { return ContentService.createTextOutput(s).setMimeType(ContentService.MimeType.TEXT); }
function json_(s) { return ContentService.createTextOutput(s).setMimeType(ContentService.MimeType.JSON); }

// ── Pure helpers (shared with the Node test) ──────────────────────────────────────────────────────────
var RE_ID = /^[a-z0-9-]{1,32}$/, RE_EV = /^[a-z_]{1,32}$/, RE_CODE = /^[A-Za-z0-9-]{1,24}$/, RE_DAY = /^\d{4}-\d{2}-\d{2}$/;
function s_(v, n) { return (typeof v === 'string') ? v.replace(/[^\w .:/|+-]/g, '').slice(0, n) : ''; }
function n_(v, lo, hi) { return (typeof v === 'number' && isFinite(v) && v >= lo && v <= hi) ? v : ''; }
function day_(v, now) { return (typeof v === 'string' && RE_DAY.test(v)) ? v : Utilities_formatDay_(now); }
function Utilities_formatDay_(d) { return d.getUTCFullYear() + '-' + ('0' + (d.getUTCMonth() + 1)).slice(-2) + '-' + ('0' + d.getUTCDate()).slice(-2); }
/* A sheet cell that looks like a date comes back from getValues() as a Date at midnight in the sheet's time zone,
 * so read the day back with local getters; plain strings pass through. */
function dayKey_(v) {
  if (v && typeof v.getFullYear === 'function') return v.getFullYear() + '-' + ('0' + (v.getMonth() + 1)).slice(-2) + '-' + ('0' + v.getDate()).slice(-2);
  return String(v);
}
function redact_(t) {
  if (typeof t !== 'string') return '';
  return t.replace(/[\w.+-]+@[\w-]+(\.[\w-]+)+/g, '[removed]').replace(/(\+?\d[\d\s().-]{7,}\d)/g, '[removed]')
          .replace(/https?:\/\/\S+/g, '[link]').replace(/\s+/g, ' ').trim().slice(0, 600);
}
// The game's own fields: up to 12 lower_snake keys, values number / boolean / single-word label. No free text.
var RE_XKEY = /^[a-z][a-z0-9_]{0,31}$/, RE_XTOK = /^[A-Za-z0-9_.:|+-]{1,40}$/, RE_GV = /^[A-Za-z0-9_.:+-]{1,40}$/;
// Refused outright: identifier-like field names, and labels that look like an IP address or a long number.
var RE_XBADKEY = /(^|_)(ids?|uid|uuid|guid|ip|user|username|name|email|mail|phone|session|token|device|fingerprint|address|school|student)(_|$)/, RE_XBADVAL = /^\d{1,3}(\.\d{1,3}){3}$|\d{6,}/;
function cleanExtra_(x) {
  if (!x || typeof x !== 'object' || Array.isArray(x)) return '';
  var out = {}, n = 0;
  Object.keys(x).forEach(function (k) {
    if (n >= 12 || !RE_XKEY.test(k) || RE_XBADKEY.test(k)) return;
    var v = x[k];
    if (typeof v === 'boolean') out[k] = v;
    else if (typeof v === 'number' && isFinite(v) && Math.abs(v) <= 1e9) out[k] = v;
    else if (typeof v === 'string' && RE_XTOK.test(v) && !RE_XBADVAL.test(v)) out[k] = v;
    else return;
    n++;
  });
  return n ? JSON.stringify(out) : '';
}
// A js_error event says where the error happened and nothing more: file (a site file's own name, or 'other'), line
// and kind (error or rejection), the twin of jsErrorWhere in web/shared/outreach.js. Anything else in those three
// fields is dropped here, whatever a client sends.
var RE_JSFILE = /^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,39}\.(?:html|js)$/;
function jsErrorExtra_(x) {
  if (!x || typeof x !== 'object' || Array.isArray(x)) return x;
  var out = {};
  Object.keys(x).forEach(function (k) { if (k !== 'file' && k !== 'line' && k !== 'kind') out[k] = x[k]; });
  if (x.file === 'other' || (typeof x.file === 'string' && RE_JSFILE.test(x.file))) out.file = x.file;
  if (out.file && out.file !== 'other' && typeof x.line === 'number' && Math.floor(x.line) === x.line && x.line > 0 && x.line <= 1e6) out.line = x.line;
  if (x.kind === 'error' || x.kind === 'rejection') out.kind = x.kind;
  return out;
}
function cleanEventRow(ev, now) {
  if (!ev || !RE_ID.test(ev.game || '') || !RE_EV.test(ev.ev || '')) return null;
  // `received` is the server's day, not its time: nothing finer than the day is ever stored.
  return [Utilities_formatDay_(now), day_(ev.day, now), ev.game, ev.ev, s_(ev.level, 40), n_(ev.value, -1e6, 1e6), n_(ev.stars, 0, 3),
          n_(ev.dur_s, 0, 86400), RE_CODE.test(ev.code || '') ? ev.code : '', ev.dev === 'touch' ? 'touch' : 'desktop', RE_GV.test(ev.gv || '') ? ev.gv : '',
          cleanExtra_(ev.ev === 'js_error' ? jsErrorExtra_(ev.x) : ev.x)];
}
function cleanQuizRows(q, now) {
  if (!q || !RE_ID.test(q.game || '')) return null;
  // A blank (pick < 0) is not an answer: dropping it keeps unanswered questions out of the accuracy figures.
  var answers = (Array.isArray(q.answers) ? q.answers : []).filter(function (a) { return a && typeof a.pick === 'number' && a.pick >= 0; }).slice(0, 20).map(function (a) {
    return { q: s_(String(a && a.q), 40), obj: s_(String(a && a.obj || ''), 40), pick: n_(a && a.pick, -1, 20), ok: !!(a && a.ok) };
  });
  var code = RE_CODE.test(q.code || '') ? q.code : '', day = day_(q.day, now);
  var score = answers.filter(function (a) { return a.ok; }).length;
  var quiz = [Utilities_formatDay_(now), day, q.game, code, q.dev === 'touch' ? 'touch' : 'desktop', score, answers.length,
              n_(q.fun, 1, 5), n_(q.learned, 1, 5), JSON.stringify(answers), q.src === 'ingame' ? 'ingame' : 'debrief', RE_GV.test(q.gv || '') ? q.gv : ''];
  return { quiz: quiz, feedback: null };   // free text is never stored
}
function cleanDesignRow_(d, now) {
  // the server-side twin of cleanDesign in web/shared/outreach.js
  if (!d || !RE_MISSION.test(d.mission || '') || (d.family !== 'lattice' && d.family !== 'bb')) return null;
  var isInt = function (v, lo, hi) { return typeof v === 'number' && Math.floor(v) === v && v >= lo && v <= hi; };
  if (!isInt(d.n, 1, 2000) || !isInt(d.k, 0, d.n)) return null;
  if (d.k > 0 && !isInt(d.d, 1, 200)) return null;
  if (typeof d.score !== 'number' || !isFinite(d.score) || d.score < 0 || d.score > 1e6) return null;
  if (typeof d.spec !== 'string' || !RE_SPEC.test(d.spec)) return null;
  return [Utilities_formatDay_(now), day_(d.day, now), d.mission, d.family, d.n, d.k, d.k > 0 ? d.d : '', !!d.dExact,
          Math.round(d.score * 1e4) / 1e4, d.spec, RE_GV.test(d.gv || '') ? d.gv : ''];
}
function cleanMapRow_(m, now) {
  // the server-side twin of cleanMap in web/shared/outreach.js: only known ids and relations survive
  if (!m || typeof m.edges !== 'string' || m.edges.length > 4000) return null;
  var seen = {}, out = [];
  m.edges.split(';').forEach(function (tok) {
    var x = /^([a-z0-9-]{1,24})>([a-z0-9-]{1,24}):([a-z-]{1,12})$/.exec(tok);
    if (!x || x[1] === x[2] || CONCEPT_IDS.indexOf(x[1]) < 0 || CONCEPT_IDS.indexOf(x[2]) < 0 || RELATION_IDS.indexOf(x[3]) < 0) return;
    var key = x[1] < x[2] ? x[1] + '|' + x[2] : x[2] + '|' + x[1];
    if (seen[key] || out.length >= MAX_MAP_EDGES) return;
    seen[key] = 1; out.push(x[1] + '>' + x[2] + ':' + x[3]);
  });
  if (!out.length) return null;
  return [Utilities_formatDay_(now), day_(m.day, now), RE_DEPTH.test(m.depth || '') ? m.depth : '', m.dev === 'touch' ? 'touch' : 'desktop',
          out.length, out.join(';'), RE_CODE.test(m.code || '') ? m.code : '', RE_GV.test(m.gv || '') ? m.gv : ''];
}
/* The combined concept map: how often each pair of concepts was linked (in either direction), the relation chosen most
 * for it, and each concept's degree. Rows with no page version count only with opts.dev. */
function mapBoard_(rows, opts) {
  var o = opts || {}, pairs = {}, deg = {}, maps = 0;
  rows.forEach(function (r) {
    if (!r[7] && !o.dev) return;
    maps++;
    String(r[5] || '').split(';').forEach(function (tok) {
      var x = /^([a-z0-9-]+)>([a-z0-9-]+):([a-z-]+)$/.exec(tok); if (!x) return;
      var a = x[1] < x[2] ? x[1] : x[2], b = x[1] < x[2] ? x[2] : x[1], k = a + '|' + b;
      var P = pairs[k] || (pairs[k] = { a: a, b: b, n: 0, rels: {} });
      P.n++; P.rels[x[3]] = (P.rels[x[3]] || 0) + 1;
      deg[a] = (deg[a] || 0) + 1; deg[b] = (deg[b] || 0) + 1;
    });
  });
  var edges = Object.keys(pairs).map(function (k) { var P = pairs[k], best = Object.keys(P.rels).sort(function (u, v) { return P.rels[v] - P.rels[u]; })[0];
    return { a: P.a, b: P.b, n: P.n, rel: best }; }).sort(function (u, v) { return v.n - u.n || (u.a + u.b < v.a + v.b ? -1 : 1); }).slice(0, MAP_TOP);
  var concepts = Object.keys(deg).map(function (id) { return { id: id, degree: deg[id] }; }).sort(function (u, v) { return v.degree - u.degree; });
  return { maps: maps, generated: new Date().toISOString(), edges: edges, concepts: concepts };
}
/* The frontier board for one mission: designs deduplicated by spec (count = times submitted, day = the earliest),
 * best score first, then larger d, then the earliest day; the top BOARD_TOP. Rows with no page version are left out
 * unless opts.dev, as in the summary. */
function frontier_(rows, mission, opts) {
  var dev = !!(opts && opts.dev), by = {};
  rows.forEach(function (r) {
    if (r[2] !== mission || (!r[10] && !dev) || !RE_SPEC.test(String(r[9]))) return;
    var spec = String(r[9]), day = dayKey_(r[1]), e = by[spec];
    if (!e) by[spec] = e = { spec: spec, family: r[3], n: Number(r[4]), k: Number(r[5]), d: r[6] === '' ? null : Number(r[6]),
                              dExact: r[7] === true || r[7] === 'TRUE' || r[7] === 'true', score: Number(r[8]), day: day, count: 0 };
    e.count++;
    if (day < e.day) e.day = day;
  });
  return Object.keys(by).map(function (k) { return by[k]; }).sort(function (a, b) {
    return (b.score - a.score) || ((b.d || 0) - (a.d || 0)) || (a.day < b.day ? -1 : a.day > b.day ? 1 : 0);
  }).slice(0, BOARD_TOP);
}

/* Aggregate the three tabs for the dashboard. Rows are arrays in TABS order. Returns only counts and averages:
 *   games{id: {opens, starts, completes, wins, losses, quizOpens, leaves, avgMinutes, levels{name: {starts, completes,
 *     starsSum}}, events{name: n}, quits{place: n}, completedPerVisit{k: n}, jsErrors[{file, line, kind, n}] (only
 *     when a js_error said where)}}, byDay{day: {game: opens}},
 *   codes{code: opens}, devices{dev: opens}, labFrom{game: arrivals at the lab},
 *   codeGames{code: {game: opens}}, codeQuiz{code: {n, ingame, avgScore, avgFun, avgLearned}},
 *   quiz{game: {n (debriefs), ingame, avgScore, avgFun, avgLearned,
 *     items{q: {objective, n, correct, picks{choice: n}, wrong{choice: n}, ingame{n, correct}}}}},
 *   feedbackCount{game: n}, totalMinutes (active minutes over every reported visit end, also per game),
 *   byMonth{YYYY-MM: {game: {opens, minutes, completes, debriefs, ingame}}}, codeTotals{code: {minutes, completes}}.
 *   Free text never leaves the sheet.
 * opts (optional): { from, to: 'YYYY-MM-DD' (inclusive; from replaces days), code: keep only that outreach session }. */
function summarize(events, quiz, feedback, days, now, opts, designs, maps) {
  var o = opts || {};
  var since = RE_DAY.test(o.from || '') ? o.from : Utilities_formatDay_(new Date(now.getTime() - days * 86400000));
  var until = RE_DAY.test(o.to || '') ? o.to : '';
  var only = RE_CODE.test(o.code || '') ? o.code : '';
  var inRange = function (d) { return String(d) >= since && (!until || String(d) <= until); };
  var out = { generated: now.toISOString ? now.toISOString() : String(now), days: days, since: since, until: until || Utilities_formatDay_(now),
              code: only, games: {}, byDay: {}, byMonth: {}, codes: {}, devices: {}, codeGames: {}, codeQuiz: {}, codeTotals: {}, quiz: {},
              feedbackCount: {}, labFrom: {}, totalMinutes: 0, unversioned: { events: 0, opens: 0, quiz: 0, included: !!o.dev } };
  // Rows without a page version (gv) came from copies not built by the site's Pages workflow: someone's own
  // machine, a test run, an old build. They are left out unless opts.dev, and counted in out.unversioned.
  var devOK = !!o.dev;
  var ver = function (G, gv) { var k = gv || 'unversioned'; return G.versions[k] || (G.versions[k] = { opens: 0, completes: 0, leaves: 0, minutes: 0, debriefs: 0, ingame: 0, answered: 0, correct: 0 }); };
  var g = function (id) {
    return out.games[id] || (out.games[id] = { opens: 0, starts: 0, completes: 0, wins: 0, losses: 0, quizOpens: 0,
      leaves: 0, durSum: 0, levels: {}, events: {}, quits: {}, completedPerVisit: {}, versions: {} });
  };
  var month = function (day, game) {
    var M = out.byMonth[day.slice(0, 7)] || (out.byMonth[day.slice(0, 7)] = {});
    return M[game] || (M[game] = { opens: 0, minutes: 0, completes: 0, debriefs: 0, ingame: 0 });
  };
  var codeT = function (c) { return out.codeTotals[c] || (out.codeTotals[c] = { minutes: 0, completes: 0 }); };
  events.forEach(function (r) {
    var day = dayKey_(r[1]), game = r[2], ev = r[3], level = r[4], stars = r[6], dur = r[7], code = r[8], dev = r[9], gv = r[10] || '';
    if (!inRange(day) || (only && code !== only)) return;
    if (!gv) { out.unversioned.events++; if (ev === 'open') out.unversioned.opens++; if (!devOK) return; }
    var G = g(game), Vr = ver(G, gv);
    if (ev === 'open') Vr.opens++;
    if (ev === 'level_complete') Vr.completes++;
    if (ev === 'leave' && dur !== '') { Vr.leaves++; Vr.minutes += Number(dur) / 60; }
    G.events[ev] = (G.events[ev] || 0) + 1;
    if (ev === 'js_error') {
      // where it happened, when the page sent it (pages from before 2026-12 did not): file, line and kind only
      var X = {}; try { X = JSON.parse(r[11] || '{}') || {}; } catch (e) { X = {}; }
      var file = X.file === 'other' || RE_JSFILE.test(String(X.file || '')) ? X.file : '', line = file && file !== 'other' && Number(X.line) > 0 ? Number(X.line) : 0;
      var kind = X.kind === 'rejection' ? 'rejection' : 'error', jk = file ? file + ':' + line + ':' + kind : '';
      if (jk) { var JE = G.jsErrors || (G.jsErrors = {}); (JE[jk] || (JE[jk] = { file: file, line: line, kind: kind, n: 0 })).n++; }
    }
    if (ev === 'open') {
      G.opens++; month(day, game).opens++;
      var D = out.byDay[day] || (out.byDay[day] = {}); D[game] = (D[game] || 0) + 1;
      if (code) {
        out.codes[code] = (out.codes[code] || 0) + 1;
        var CG = out.codeGames[code] || (out.codeGames[code] = {}); CG[game] = (CG[game] || 0) + 1;
      }
      if (String(level).indexOf('from:') === 0) { var src = String(level).slice(5); out.labFrom[src] = (out.labFrom[src] || 0) + 1; }
      out.devices[dev] = (out.devices[dev] || 0) + 1;
    }
    if (ev === 'start') G.starts++;
    if (ev === 'win') G.wins++;
    if (ev === 'lose') G.losses++;
    if (ev === 'quiz_open') G.quizOpens++;
    if (ev === 'leave') {
      // Where visits end: the last place the page reported, and how many levels the visit completed.
      var at = level || 'unknown', done = r[5] === '' ? 0 : Number(r[5]);
      G.quits[at] = (G.quits[at] || 0) + 1;
      G.completedPerVisit[done] = (G.completedPerVisit[done] || 0) + 1;
      if (dur !== '') {
        G.leaves++; G.durSum += Number(dur); month(day, game).minutes += Number(dur) / 60;
        if (code) codeT(code).minutes += Number(dur) / 60;
      }
    }
    if (level && (ev === 'level_start' || ev === 'level_complete')) {
      var L = G.levels[level] || (G.levels[level] = { starts: 0, completes: 0, starsSum: 0 });
      if (ev === 'level_start') L.starts++;
      else {
        L.completes++; G.completes++; month(day, game).completes++; if (code) codeT(code).completes++;
        if (stars !== '') L.starsSum += Number(stars);
      }
    }
  });
  Object.keys(out.games).forEach(function (id) {
    var G = out.games[id]; G.avgMinutes = G.leaves ? Math.round(G.durSum / G.leaves / 6) / 10 : null;
    // jsErrors: [{ file, line, kind, n }], most loads first (only when some js_error said where)
    if (G.jsErrors) G.jsErrors = Object.keys(G.jsErrors).map(function (k) { return G.jsErrors[k]; }).sort(function (a, b) { return b.n - a.n || (a.file + a.line < b.file + b.line ? -1 : 1); });
    Object.keys(G.versions).forEach(function (k) { var V = G.versions[k]; V.avgMinutes = V.leaves ? Math.round(V.minutes / V.leaves * 10) / 10 : null; V.minutes = Math.round(V.minutes * 10) / 10; });
    G.totalMinutes = Math.round(G.durSum / 6) / 10; out.totalMinutes += G.durSum / 60; delete G.durSum;
  });
  out.totalMinutes = Math.round(out.totalMinutes * 10) / 10;
  var r1 = function (x) { return Math.round(x * 10) / 10; };
  Object.keys(out.byMonth).forEach(function (m) { Object.keys(out.byMonth[m]).forEach(function (id) { out.byMonth[m][id].minutes = r1(out.byMonth[m][id].minutes); }); });
  Object.keys(out.codeTotals).forEach(function (c) { out.codeTotals[c].minutes = r1(out.codeTotals[c].minutes); });
  // In-game answers (one question each, r[10] === 'ingame') feed the score and the item accuracy but are not
  // counted as debriefs: n counts debriefs, ingame counts in-game answers.
  var tally = function (Q, r) {
    if (r[10] === 'ingame') Q.ingame++; else Q.n++;
    Q.scoreSum += Number(r[5]) || 0; Q.itemsSum += Number(r[6]) || 0;
    if (r[7] !== '') { Q.fun[0] += Number(r[7]); Q.fun[1]++; }
    if (r[8] !== '') { Q.learned[0] += Number(r[8]); Q.learned[1]++; }
  };
  var finish = function (Q) {
    Q.avgScore = Q.itemsSum ? Math.round(Q.scoreSum / Q.itemsSum * 1000) / 1000 : null;
    Q.avgFun = Q.fun[1] ? Math.round(Q.fun[0] / Q.fun[1] * 100) / 100 : null;
    Q.avgLearned = Q.learned[1] ? Math.round(Q.learned[0] / Q.learned[1] * 100) / 100 : null;
    delete Q.scoreSum; delete Q.itemsSum; delete Q.fun; delete Q.learned;
  };
  var blank = function () { return { n: 0, ingame: 0, scoreSum: 0, itemsSum: 0, fun: [0, 0], learned: [0, 0] }; };
  quiz.forEach(function (r) {
    var day = dayKey_(r[1]), game = r[2], code = r[3], gv = r[11] || '';
    if (!inRange(day) || (only && code !== only)) return;
    if (!gv) { out.unversioned.quiz++; if (!devOK) return; }
    if (r[10] === 'ingame') month(day, game).ingame++; else month(day, game).debriefs++;
    var Q = out.quiz[game] || (out.quiz[game] = blank());
    if (!Q.items) Q.items = {};
    tally(Q, r);
    if (code) tally(out.codeQuiz[code] || (out.codeQuiz[code] = blank()), r);
    var answers = []; try { answers = JSON.parse(r[9] || '[]'); } catch (e) {}
    var Vq = ver(g(game), gv); if (r[10] === 'ingame') Vq.ingame++; else Vq.debriefs++;
    answers.forEach(function (a) { Vq.answered++; if (a.ok) Vq.correct++; });
    answers.forEach(function (a) {
      var I = Q.items[a.q] || (Q.items[a.q] = { objective: a.obj, n: 0, correct: 0, picks: {}, wrong: {}, ingame: { n: 0, correct: 0 } });
      I.n++; if (a.ok) I.correct++; I.picks[a.pick] = (I.picks[a.pick] || 0) + 1;
      if (!a.ok) I.wrong[a.pick] = (I.wrong[a.pick] || 0) + 1;
      if (r[10] === 'ingame') { I.ingame.n++; if (a.ok) I.ingame.correct++; }
    });
  });
  Object.keys(out.quiz).forEach(function (id) { finish(out.quiz[id]); });
  Object.keys(out.codeQuiz).forEach(function (c) { finish(out.codeQuiz[c]); });
  // design submissions per mission (rows with no page version only with opts.dev)
  out.designs = {};
  (designs || []).forEach(function (r) {
    if (!inRange(dayKey_(r[1])) || (!r[10] && !devOK)) return;
    out.designs[r[2]] = (out.designs[r[2]] || 0) + 1;
  });
  feedback.forEach(function (r) { if (inRange(dayKey_(r[1])) && (!only || r[3] === only)) out.feedbackCount[r[2]] = (out.feedbackCount[r[2]] || 0) + 1; });
  out.maps = mapBoard_((maps || []).filter(function (r) { return inRange(dayKey_(r[1])) && (!only || r[6] === only); }), { dev: devOK });
  return out;
}

/* Retention. Nothing written is collected, but a deployment of an older version could have written free text
 * to the `feedback` tab: purgeOld deletes every such row older than RETAIN_DAYS, and anything at all in that tab
 * when purgeFeedbackNow is run. Run setupRetention once (Apps Script editor > Run) to install a daily trigger. */
var RETAIN_DAYS = 365;
function setupRetention() {
  ScriptApp.getProjectTriggers().forEach(function (t) { if (t.getHandlerFunction() === 'purgeOld') ScriptApp.deleteTrigger(t); });
  ScriptApp.newTrigger('purgeOld').timeBased().everyDays(1).atHour(3).create();
}
function purgeOld() { purgeRows_('feedback', RETAIN_DAYS); }
function purgeFeedbackNow() { purgeRows_('feedback', 0); }
function purgeRows_(name, keepDays) {
  var ss = SpreadsheetApp.getActiveSpreadsheet(), sh = ss.getSheetByName(name);
  if (!sh || sh.getLastRow() < 2) return 0;
  var rows = sh.getRange(2, 1, sh.getLastRow() - 1, 1).getValues(), cutoff = Date.now() - keepDays * 86400000, gone = 0;
  for (var i = rows.length - 1; i >= 0; i--) {
    var t = rows[i][0] instanceof Date ? rows[i][0].getTime() : Date.parse(rows[i][0]);
    if (!(t >= cutoff)) { sh.deleteRow(i + 2); gone++; }
  }
  return gone;
}

/* ── Export for AI ────────────────────────────────────────────────────────────────────────────────────
 * A menu in the Sheet ("Qublitz outreach > Export for AI") writes every row as one JSON object per line (JSONL)
 * to a file in your Google Drive, next to a short field dictionary. It runs as you and never touches the public
 * web app, so the raw rows are never served to anyone. Hand the two files, plus web/learning/*.js and
 * tools/outreach-collector/AI-GUIDE.md from the repo, to an AI to analyse (see AI-GUIDE.md for a prompt). */
function onOpen() {
  SpreadsheetApp.getUi().createMenu('Qublitz outreach')
    .addItem('Export for AI (JSONL to Drive)', 'exportForAI')
    .addItem('Install daily retention clean-up', 'setupRetention')
    .addToUi();
}
var DICTIONARY = [
  '# Qublitz outreach export: field dictionary',
  'One JSON object per line. "table" says which tab it came from.',
  'events: day (YYYY-MM-DD), game (page id), event (lower_snake name), level (level/step/place, may be "a|b"),',
  '  value (number; meaning depends on the event: score, P at measure, levels completed this visit for "leave"),',
  '  stars (0-3), dur_s (active seconds, on "leave"), code (outreach session label), device (desktop|touch),',
  '  gv (page version: date its files last changed + site commit), extra (object of game-specific fields;',
  '  for js_error: file (a site file name, or "other"), line and kind (error|rejection), never the message).',
  'quiz: day, game, code, device, score and n (right / answered), fun and learned (1-5 ratings, may be empty),',
  '  answers (list of {q: question id, obj: learning objective id, pick: choice index, ok: right?}),',
  '  source (ingame: answered inside the game; debrief: end card), gv.',
  'designs: day, mission (ErrorSweeper design mission id), family (lattice|bb), n, k, d (distance; empty if k = 0),',
  '  d_exact (true if d was proven by exhaustive search), score (the mission\'s figure of merit), spec (compact',
  '  layout string the game can reload), gv.',
  'maps: day, depth (curious|student|engineer|researcher, as chosen in the site bar), device, n (links), edges',
  '  ("a>b:relation;…", concept ids and relations from web/learning/concepts.js), code, gv.',
  'Question and objective text: web/learning/<game>.js in https://github.com/mvwf/qublitz (the quiz list,',
  '  choices in index order). There are no identifiers: rows cannot be linked to a person or to each other.',
].join('\n');
/* Pure: header row + data rows → plain objects, with the JSON columns parsed. Also used by the Node test. */
function rowsToRecords_(table, header, rows) {
  return rows.map(function (r) {
    var o = { table: table };
    header.forEach(function (h, i) {
      var v = r[i];
      if (v instanceof Date) v = Utilities_formatDay_(v);
      if ((h === 'extra' || h === 'answers') && typeof v === 'string' && v) { try { v = JSON.parse(v); } catch (e) {} }
      if (h === 'received') return;                       // the day is already in "day"
      if (v === '' || v == null) return;
      o[h] = v;
    });
    return o;
  });
}
function exportForAI() {
  var lines = [];
  ['events', 'quiz', 'designs', 'maps'].forEach(function (name) {
    var sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(name);
    if (!sh || sh.getLastRow() < 2) return;
    var header = sh.getRange(1, 1, 1, sh.getLastColumn()).getValues()[0];
    var rows = sh.getRange(2, 1, sh.getLastRow() - 1, header.length).getValues();
    rowsToRecords_(name, header, rows).forEach(function (o) { lines.push(JSON.stringify(o)); });
  });
  var stamp = Utilities_formatDay_(new Date());
  var data = DriveApp.createFile('qublitz-outreach-' + stamp + '.jsonl', lines.join('\n'), 'application/json');
  var dict = DriveApp.createFile('qublitz-outreach-' + stamp + '-README.md', DICTIONARY, 'text/markdown');
  var msg = 'Wrote ' + lines.length + ' records to "' + data.getName() + '" and the field dictionary to "' + dict.getName() + '" in My Drive.';
  try { SpreadsheetApp.getUi().alert(msg); } catch (e) {}
  return msg;
}

if (typeof module !== 'undefined') module.exports = { TABS: TABS, cleanEventRow: cleanEventRow, cleanQuizRows: cleanQuizRows, cleanDesignRow_: cleanDesignRow_, frontier_: frontier_, cleanMapRow_: cleanMapRow_, mapBoard_: mapBoard_, CONCEPT_IDS: CONCEPT_IDS, RELATION_IDS: RELATION_IDS, summarize: summarize, redact_: redact_, cleanExtra_: cleanExtra_, jsErrorExtra_: jsErrorExtra_, rowsToRecords_: rowsToRecords_ };
