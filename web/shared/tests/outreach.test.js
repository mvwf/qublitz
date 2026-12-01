// Tests for the outreach kit: the browser-side sanitising in web/shared/outreach.js and the collector's
// validation and aggregation in tools/outreach-collector/Code.gs (both load in Node without a DOM).
'use strict';
const path = require('path');
const root = path.join(__dirname, '..', '..', '..');
const kit = require(path.join(root, 'web/shared/outreach.js'));
const gs = require(path.join(root, 'tools/outreach-collector/Code.gs'));
global.window = {}; require(path.join(root, 'web/learning/manifest.js')); const GAMES = global.window.QL_GAMES;

let fails = 0;
// most checks below use rows without a page version, so they ask the summary to include them (dev: '1')
const summ = (e, q, f, d, n, o) => gs.summarize(e, q, f, d, n, Object.assign({ dev: '1' }, o || {}));
const check = (name, ok, detail) => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  · ' + detail : ''}`); if (!ok) fails++; };

// depth tags: 'x' only, 'x+' and deeper, '-x' up to x; untagged or unknown tags show everywhere
{
  const m = kit.depthMatch;
  check('depth: untagged content shows at every depth', kit.DEPTHS.every(d => m(undefined, d) && m('', d) && m('banana', d)));
  check('depth: "engineer+" shows for engineer and researcher only', !m('engineer+', 'curious') && !m('engineer+', 'student') && m('engineer+', 'engineer') && m('engineer+', 'researcher'));
  check('depth: "-student" shows for curious and student only', m('-student', 'curious') && m('-student', 'student') && !m('-student', 'engineer'));
  check('depth: "curious researcher" lists two depths', m('curious researcher', 'curious') && m('curious researcher', 'researcher') && !m('curious researcher', 'student'));
  const ev = kit.cleanEvent('beamline', 'open', { depth: 'engineer' }, { day: '2026-11-08', dev: 'touch' });
  check('the depth travels as a one-word label in x', ev && ev.x && ev.x.depth === 'engineer');
}

// the challenge tracker: kept by its nearest corner and always on screen
{
  const A = kit.panelAnchor, P = kit.panelPlace;
  const a1 = A({ left: 1000, top: 600, width: 300, height: 120 }, 1366, 768);
  check('tracker: a panel dropped bottom right is kept by that corner', a1.h === 'r' && a1.x === 66 && a1.v === 'b' && a1.y === 48, JSON.stringify(a1));
  const a2 = A({ left: 20, top: 30, width: 300, height: 120 }, 1366, 768);
  check('tracker: a panel dropped top left is kept by that corner', a2.h === 'l' && a2.x === 20 && a2.v === 't' && a2.y === 30);
  const p1 = P(a1, 300, 400, 1366, 768);
  check('tracker: unfolding grows away from the corner it sits against', p1.left === 1000 && p1.top === 768 - 48 - 400, JSON.stringify(p1));
  const p2 = P(a1, 300, 120, 390, 700);
  check('tracker: a narrower window keeps it on screen', p2.left === 390 - 66 - 300 && p2.left >= 8 && p2.top + 120 <= 700 - 8, JSON.stringify(p2));
  const p3 = P({ h: 'l', x: 5000, v: 't', y: -300 }, 300, 120, 1366, 768);
  check('tracker: a far off-screen spot is clamped inside an 8 px margin', p3.left === 1366 - 300 - 8 && p3.top === 8, JSON.stringify(p3));
  const p4 = P({ h: 'l', x: 50, v: 't', y: 50 }, 500, 900, 390, 600);
  check('tracker: a panel larger than the window keeps its top left corner on screen', p4.left === 8 && p4.top === 8);
  check('tracker: anchors round trip through place', JSON.stringify(P(A({ left: 200, top: 500, width: 280, height: 90 }, 1366, 768), 280, 90, 1366, 768)) === JSON.stringify({ left: 200, top: 500 }));
  check('tracker: stored positions are validated', kit.panelAnchorOk(a1) && !kit.panelAnchorOk(null) && !kit.panelAnchorOk({ h: 'x', x: 1, v: 't', y: 1 }) &&
    !kit.panelAnchorOk({ h: 'l', x: '1', v: 't', y: 1 }) && !kit.panelAnchorOk({ h: 'l', x: NaN, v: 'b', y: 1 }));
  const C = kit.panelCorner;
  check('tracker: bottom left and unknown corners keep the stylesheet default', C('bl') === null && C() === null && C('xx') === null && C(3) === null);
  check('tracker: a page corner is a valid anchor 14 px in', kit.panelAnchorOk(C('br')) && JSON.stringify(C('tr')) === JSON.stringify({ h: 'r', x: 14, v: 't', y: 14 }));
  const p5 = P(C('br'), 300, 200, 1366, 768);
  check('tracker: bottom right sits 14 px from both edges', p5.left === 1366 - 300 - 14 && p5.top === 768 - 200 - 14, JSON.stringify(p5));
}

// hints open on request, never on a timer unless the page asks
{
  const H = kit.hintShown, base = { hasHint: true, opened: undefined, misses: 0, missHint: 1, hintAfter: null, secs: 600 };
  check('hint: closed by default, even after 10 minutes on the step', !H(base));
  check('hint: the Show hint button opens it and Hide hint closes it', H({ ...base, opened: true }) && !H({ ...base, opened: false, misses: 5 }));
  check('hint: opens by itself after a reported failed attempt', !H({ ...base, misses: 0 }) && H({ ...base, misses: 1 }) && !H({ ...base, misses: 1, missHint: 2 }) && H({ ...base, misses: 2, missHint: 2 }));
  check('hint: hintAfterMisses 0 turns the miss rule off', !H({ ...base, misses: 9, missHint: 0 }));
  check('hint: a page that sets hintAfter keeps its timer', !H({ ...base, hintAfter: 60, secs: 59 }) && H({ ...base, hintAfter: 60, secs: 61 }));
  check('hint: a step without a hint shows none', !H({ ...base, hasHint: false, opened: true }) && !H(null));
}

// Show me folds the tracker only when it would cover the control
{
  const O = kit.rectsOverlap, panel = { left: 14, top: 590, right: 354, bottom: 754 };
  check('show me: a control under the tracker overlaps it', O(panel, { left: 100, top: 700, right: 200, bottom: 730 }));
  check('show me: a control beside or above it does not', !O(panel, { left: 360, top: 600, right: 500, bottom: 640 }) && !O(panel, { left: 20, top: 300, right: 300, bottom: 590 }) && !O(panel, null));
}

// predictions and tolerances
{
  const W = kit.withinTol, P = kit.predictCheck;
  check('tolerance: inside, on the edge (with rounding noise) and outside', W(0.113, 0.1111, 0.005) && W(0.1161, 0.1111, 0.005) && W(0.1 + 0.2, 0.3, 0) && !W(0.1171, 0.1111, 0.005));
  check('tolerance: non-numbers never pass', !W(NaN, 1, 1) && !W('1', 1, 1) && !W(1, undefined, 1) && !W(Infinity, 1, 1e9) && W(1, 1, undefined));
  const mc = { q: 'Which?', choices: ['a', 'b', 'c'], answer: 1 };
  check('predict: a choice is right or wrong, nothing picked is not an answer', P(mc, 1).ok && !P(mc, 2).ok && P(mc, 2).kind === 'choice' && P(mc, -1) === null && P(mc, 3) === null && P(mc, undefined) === null);
  const nm = { q: 'f?', answer: 2.76, tol: 0.1 };
  check('predict: a number within tol is right', P(nm, 2.7).ok && P(nm, 2.86).ok && !P(nm, 2.9).ok && P(nm, NaN) === null);
  check('predict: tol defaults to 2 % of the answer', P({ q: 'x', answer: 100 }, 101.9).ok && !P({ q: 'x', answer: 100 }, 102.5).ok && P({ q: 'x', answer: 0 }, 0).ok);
  const N = kit.parseNum;
  check('typed numbers: decimal comma, spaces, exponents; junk is NaN', N(' 0.25 ') === 0.25 && N('1,5') === 1.5 && N('-3') === -3 && N('2e-3') === 0.002 && N('.5') === 0.5 &&
    isNaN(N('')) && isNaN(N('abc')) && isNaN(N('1.2.3')) && isNaN(N(null)) && N(7) === 7);
}

// find-the-time marks and near-miss readouts
{
  const M = kit.nearMiss;
  const a = M([{ name: 'f₀', value: 101, target: 100, tol: 2 }, { name: 'v', value: 60, target: 50, tol: 4 }, { name: 't₀', value: 3.1, target: 3, tol: 0.2 }]);
  check('near miss: the worst parameter is measured in its own tolerance', a.worst === 'v' && a.off === 2.5 && !a.ok && Math.abs(a.closeness - 0.4) < 1e-9, JSON.stringify(a));
  const b = M([{ name: 'f₀', value: 101, target: 100, tol: 2 }, { name: 'v', value: 53.9, target: 50, tol: 4 }]);
  check('near miss: all within tolerance is ok with closeness 1', b.ok && b.closeness === 1 && b.worst === 'v');
  check('near miss: unusable parameters are skipped, none at all gives null', M([{ name: 'x', value: 1, target: 1, tol: 0 }]) === null && M([]) === null && M(null) === null);
  const F = kit.fmtTol;
  check('mark readout: decimals follow the tolerance', F(0.11804, 0.005) === '0.1180' && F(2.7612, 0.1) === '2.76' && F(512.4, 5) === '512.4' && F(1.23456, 0) === '1.235', [F(0.11804, 0.005), F(2.7612, 0.1), F(512.4, 5)].join(' '));
  check('mark: 1/9 within ±0.005 passes at 0.115 and fails at 0.117', kit.withinTol(0.115, 1 / 9, 0.005) && !kit.withinTol(0.117, 1 / 9, 0.005));
}

// concept maps: only vocabulary ids and relations survive, in the browser and on the server, and the two lists match
{
  const V = require(path.join(root, 'web/learning/concepts.js'));
  const ids = V.CONCEPTS.map(c => c.id), rels = V.RELATIONS.map(r => r.id);
  check('collector concept ids match web/learning/concepts.js', JSON.stringify(gs.CONCEPT_IDS) === JSON.stringify(ids), ids.filter(i => !gs.CONCEPT_IDS.includes(i)).concat(gs.CONCEPT_IDS.filter(i => !ids.includes(i))).join(','));
  check('collector relations match web/learning/concepts.js', JSON.stringify(gs.RELATION_IDS) === JSON.stringify(rels));
  check('concept ids are unique and well formed', new Set(ids).size === ids.length && ids.every(i => /^[a-z0-9-]{1,24}$/.test(i)));
  const raw = 'qubit>superposition:part-of;t1>decoherence:causes;jo-smith>qubit:related;qubit>qubit:related;superposition>qubit:causes;t2>t1:hates;mode>frequency:related';
  const m = kit.cleanMap({ edges: raw, depth: 'engineer' }, { day: '2026-11-08', dev: 'touch' }, ids, rels);
  check('cleanMap keeps known links once, drops unknown ids, self-links, repeats and unknown relations',
    m && m.edges === 'qubit>superposition:part-of;t1>decoherence:causes;mode>frequency:related' && m.n === 3 && m.depth === 'engineer', m && m.edges);
  check('cleanMap refuses a map with nothing valid', kit.cleanMap({ edges: 'hello>world:related' }, {}, ids, rels) === null);
  const row = gs.cleanMapRow_({ edges: raw, depth: 'student', dev: 'touch', gv: '2026-11-08+abc' }, new Date('2026-11-08T12:00:00Z'));
  check('collector keeps the same links and no others', row && row[5] === 'qubit>superposition:part-of;t1>decoherence:causes;mode>frequency:related' && row[4] === 3 && row[2] === 'student');
  const B = gs.mapBoard_([['', '2026-11-08', 'student', 'desktop', 2, 'qubit>superposition:part-of;t1>decoherence:causes', '', 'v1'],
    ['', '2026-11-08', 'curious', 'touch', 1, 'superposition>qubit:related', '', 'v1'], ['', '2026-11-08', '', 'touch', 1, 'mode>frequency:related', '', '']], {});
  const top = B.edges[0];
  check('the combined map counts a pair in either direction, and skips unversioned rows', B.maps === 2 && top.a === 'qubit' && top.b === 'superposition' && top.n === 2 && !B.edges.some(e => e.a === 'frequency' || e.b === 'frequency'));
}

// redaction: identifying text never survives, ordinary text does
const r = kit.redact('I am jo.smith+x@dartmouth.edu, call 603-555-0199 or see https://x.y/z. Rotations   about x!');
check('redact removes emails, phone numbers and links, keeps the rest', !/@|555|https/.test(r) && /Rotations about x!/.test(r), r);
check('redact caps length at 600', kit.redact('a'.repeat(5000)).length === 600);
check('collector redacts the same way', gs.redact_('mail me a@b.co') === 'mail me [removed]');

// events: only known shapes pass
const ctx = { day: '2026-11-05', dev: 'desktop', code: 'SCIFAIR26' };
const e = kit.cleanEvent('beamline', 'level_complete', { level: 'half', stars: 3, dur_s: 12.4, junk: 'x' }, ctx);
check('cleanEvent keeps game, event, level, stars, duration and code', e && e.level === 'half' && e.stars === 3 && e.dur_s === 12 && e.code === 'SCIFAIR26' && !('junk' in e));
check('cleanEvent rejects bad ids', kit.cleanEvent('Beam Line', 'open', {}, ctx) === null && kit.cleanEvent('beamline', 'drop table', {}, ctx) === null);
check('cleanEvent drops a bad outreach code', !('code' in kit.cleanEvent('rider', 'open', {}, { ...ctx, code: '<script>' })));

// quiz: score is recomputed from the answers, and no text survives (there is no free text by design)
const q = kit.cleanQuiz('copter', { answers: [{ q: 'q1', obj: 'o1', pick: 0, ok: true }, { q: 'q2', obj: 'o2', pick: 2, ok: false }],
  fun: 5, learned: 4, txt_learned: 'rotations! me@x.org', txt_confusing: '' }, ctx);
check('cleanQuiz recomputes score and drops any text fields', q.score === 1 && q.n === 2 && q.fun === 5 && !('txt_learned' in q) && !('txt_confusing' in q) && !JSON.stringify(q).includes('me@x.org'));

// collector rows and summary
const now = new Date('2026-11-05T12:00:00Z');
const rows = [
  gs.cleanEventRow({ game: 'beamline', ev: 'open', day: '2026-11-05', dev: 'desktop', code: 'SCIFAIR26' }, now),
  gs.cleanEventRow({ game: 'beamline', ev: 'level_start', level: 'half', day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'beamline', ev: 'level_complete', level: 'half', stars: 3, day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'beamline', ev: 'leave', dur_s: 120, day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'rider', ev: 'open', day: '2025-01-01' }, now),            // outside 90 days
  gs.cleanEventRow({ game: 'BAD', ev: 'open' }, now),
].filter(Boolean);
check('collector rejects a bad event row', rows.length === 5);
const qz = gs.cleanQuizRows({ game: 'beamline', day: '2026-11-05', answers: [{ q: 'q1', obj: 'o1', pick: 1, ok: true }, { q: 'q2', obj: 'o2', pick: 0, ok: false }],
  fun: 4, learned: 5, txt_learned: 'phase sets the axis', txt_confusing: 'call 603 555 0199' }, now);
check('collector stores no free text, even if a client sends it', qz.quiz[5] === 1 && qz.feedback === null && !JSON.stringify(qz).includes('phase sets the axis') && !JSON.stringify(qz).includes('555'));
const S = summ(rows, [qz.quiz], [], 90, now);
const B = S.games.beamline;
check('summary counts opens, level funnel and average minutes', B.opens === 1 && B.levels.half.starts === 1 && B.levels.half.completes === 1 && B.avgMinutes === 2);
check('summary skips rows outside the window', !S.games.rider);
check('summary has quiz accuracy per item and ratings', S.quiz.beamline.items.q1.correct === 1 && S.quiz.beamline.avgScore === 0.5 && S.quiz.beamline.avgFun === 4);
check('summary contains no free text', !JSON.stringify(S).includes('phase sets the axis'));
check('summary splits by outreach code', S.codes.SCIFAIR26 === 1);
check('summary splits outreach codes by game', S.codeGames.SCIFAIR26.beamline === 1 && Object.keys(S.codeGames).length === 1);
check('summary records the wrong picks per item', S.quiz.beamline.items.q2.wrong[0] === 1 && Object.keys(S.quiz.beamline.items.q1.wrong).length === 0);

// quizzes per outreach code: n, score and ratings, and no code means no entry
const coded = [gs.cleanQuizRows({ game: 'rider', day: '2026-11-04', code: 'SCIFAIR26', answers: [{ q: 'q1', pick: 0, ok: true }, { q: 'q2', pick: 1, ok: true }], fun: 5, learned: 3 }, now).quiz,
  gs.cleanQuizRows({ game: 'copter', day: '2026-11-04', code: 'SCIFAIR26', answers: [{ q: 'q1', pick: 2, ok: false }, { q: 'q2', pick: 1, ok: true }], fun: 3 }, now).quiz,
  qz.quiz];
const SC = summ([], coded, [], 90, now);
const CQ = SC.codeQuiz.SCIFAIR26;
check('summary aggregates quizzes per outreach code', CQ && CQ.n === 2 && CQ.avgScore === 0.75 && CQ.avgFun === 4 && CQ.avgLearned === 3 && Object.keys(SC.codeQuiz).length === 1,
  JSON.stringify(CQ));

// a day cell that Sheets turned into a Date still lands on the right day
const dated = gs.cleanEventRow({ game: 'drum', ev: 'open', day: '2026-11-03' }, now); dated[1] = new Date(2026, 10, 3);
const S3 = summ([dated], [], [], 7, now);
check('summary reads day cells that Sheets stored as dates', S3.byDay['2026-11-03'] && S3.byDay['2026-11-03'].drum === 1, JSON.stringify(S3.byDay));

// the private review feed was removed with the free text: the collector exports no review helpers
check('no review feed is exported', !('reviewFeed' in gs) && !('reviewKeyOk' in gs));

// engagement totals, months, date ranges and the outreach-code filter (for the dashboard's report)
const ER = [
  gs.cleanEventRow({ game: 'copter', ev: 'open', day: '2026-10-30', code: 'FAIR' }, now),
  gs.cleanEventRow({ game: 'copter', ev: 'level_complete', level: 'hover', day: '2026-10-30', code: 'FAIR' }, now),
  gs.cleanEventRow({ game: 'copter', ev: 'leave', dur_s: 600, day: '2026-10-30', code: 'FAIR' }, now),
  gs.cleanEventRow({ game: 'copter', ev: 'open', day: '2026-11-02' }, now),
  gs.cleanEventRow({ game: 'copter', ev: 'leave', dur_s: 300, day: '2026-11-02' }, now),
  gs.cleanEventRow({ game: 'rider', ev: 'leave', dur_s: 120, day: '2026-11-03' }, now),
];
const EQ = [gs.cleanQuizRows({ game: 'copter', day: '2026-10-30', code: 'FAIR', answers: [{ q: 'q1', pick: 0, ok: true }], fun: 5 }, now).quiz,
  gs.cleanQuizRows({ game: 'copter', day: '2026-11-02', src: 'ingame', answers: [{ q: 'q1', pick: 1, ok: false }] }, now).quiz];
const E1 = summ(ER, EQ, [], 90, now);
check('summary totals active minutes per game and overall', E1.games.copter.totalMinutes === 15 && E1.games.rider.totalMinutes === 2 && E1.totalMinutes === 17, JSON.stringify([E1.games.copter.totalMinutes, E1.totalMinutes]));
check('summary groups visits, minutes, completions and answers by month', E1.byMonth['2026-10'].copter.opens === 1 && E1.byMonth['2026-10'].copter.minutes === 10 &&
  E1.byMonth['2026-10'].copter.completes === 1 && E1.byMonth['2026-10'].copter.debriefs === 1 && E1.byMonth['2026-11'].copter.ingame === 1 && E1.byMonth['2026-11'].copter.minutes === 5);
check('summary totals minutes and completions per outreach code', E1.codeTotals.FAIR.minutes === 10 && E1.codeTotals.FAIR.completes === 1);
const E2 = summ(ER, EQ, [], 90, now, { from: '2026-11-01', to: '2026-11-02' });
check('summary honours from/to (inclusive)', E2.since === '2026-11-01' && E2.until === '2026-11-02' && E2.games.copter.opens === 1 && !E2.games.rider && E2.quiz.copter.ingame === 1 && E2.quiz.copter.n === 0);
const E3 = summ(ER, EQ, [], 90, now, { code: 'FAIR' });
check('summary keeps only one outreach code when asked', E3.code === 'FAIR' && E3.games.copter.opens === 1 && E3.totalMinutes === 10 && E3.quiz.copter.n === 1 && !E3.quiz.copter.ingame);
check('summary ignores a malformed range or code', summ(ER, EQ, [], 90, now, { from: 'yesterday', code: '<x>' }).games.rider.leaves === 1);

// insights: each rule fires below its threshold once enough people were measured, and flags rank by n × gap
const IN = require(path.join(root, 'web/outreach/insights.js'));
const specs = { beamline: { id: 'beamline', title: 'Beamline', objectives: [{ id: 'axis', text: 'Relate <b>phase</b> to axis' }],
  quiz: [{ id: 'q3', objective: 'axis', q: 'Which axis?', choices: ['x', 'y', '&minus;x', 'z'], answer: 1 }] } };
const item = (n, correct, wrong) => ({ objective: 'axis', n, correct, picks: {}, wrong });
const sum = {
  games: {
    beamline: { opens: 80, quizOpens: 80, leaves: 60, avgMinutes: 4, levels: { easy: { starts: 50, completes: 45 }, hard: { starts: 30, completes: 6 }, rare: { starts: 4, completes: 0 } } },
    rider: { opens: 20, quizOpens: 4, leaves: 20, avgMinutes: 0.4, levels: {} },
    hub: { opens: 300, leaves: 200, avgMinutes: 0.2, levels: {} },
  },
  quiz: {
    beamline: { n: 30, avgFun: 4.2, avgLearned: 2.5, items: { q3: item(40, 12, { 0: 3, 2: 22, 3: 3 }), q4: item(40, 30, { 0: 10 }), q5: item(6, 0, { 1: 6 }) } },
    rider: { n: 3, avgFun: 1.5, avgLearned: 1.5, items: {} },
  },
};
const F = IN.insights(sum, specs, { beamline: 'Beamline', rider: 'Rabi Rider' });
const kinds = F.map(f => f.kind + ':' + f.game + ':' + f.ref);
check('insights flag the low-accuracy quiz item with its misconception', F.some(f => f.kind === 'quiz' && f.ref === 'q3' && /possible misconception: “−x”/.test(f.evidence) && /phase to axis/.test(f.fix)), kinds.join(' '));
check('insights skip items above 50% or with too few answers', !kinds.includes('quiz:beamline:q4') && !kinds.includes('quiz:beamline:q5'));
check('insights flag a level with a low completion ratio, not a rarely played one', kinds.includes('level:beamline:hard') && !kinds.includes('level:beamline:easy') && !kinds.includes('level:beamline:rare'));
check('insights flag low ratings only with enough quizzes', kinds.includes('rating:beamline:learned') && !kinds.includes('rating:beamline:fun') && !kinds.some(k => k.startsWith('rating:rider')));
check('insights flag debrief drop-off', kinds.includes('dropoff:beamline:debrief') && !kinds.some(k => k.startsWith('dropoff:rider')));
check('insights flag short visits but not on the hub', kinds.includes('time:rider:time') && !kinds.some(k => k.startsWith('time:hub')));
check('insights rank by n × relative gap', F.every((f, i) => i === 0 || F[i - 1].impact >= f.impact) && F[0].kind === 'dropoff' && F[0].impact === 20 && F[1].ref === 'q3',
  F.map(f => f.ref + '=' + f.impact).join(' '));
const stopSum = { games: { rider: { opens: 100, levels: { a: { starts: 90, completes: 80 }, b: { starts: 60, completes: 30 }, c: { starts: 30, completes: 28 }, d: { starts: 20, completes: 3 } },
  quits: { menu: 40, a: 8, 'b|boss': 33, c: 4, d: 6 } } } };
const endSum = { games: { copter: { opens: 50, levels: { a: { starts: 50, completes: 45 }, last: { starts: 40, completes: 36 } }, quits: { a: 10, last: 40 } } } };
check('insights do not flag the last level when people finish it and leave', !IN.insights(endSum, {}, {}).some(f => f.kind === 'stop'));
const SF = IN.insights(stopSum, {}, {}).filter(f => f.kind === 'stop');
check('insights flag a stop hotspot against the share that reach it', SF.length === 1 && SF[0].kind === 'stop' && SF[0].ref === 'b|boss' && /33 visits ended there of 60 that started b, 30 of them without finishing/.test(SF[0].evidence),
  SF.map(f => f.kind + ':' + f.ref + ' ' + f.evidence).join(' | '));
check('topWrong falls back to picks minus the right answer', IN.topWrong({ n: 10, correct: 4, picks: { 0: 1, 1: 4, 3: 5 } }, specs.beamline.quiz[0]).text === 'z');
check('insights tolerate an empty summary', IN.insights({}, {}, {}).length === 0 && IN.insights(null).length === 0);

// quit map, visit depth, in-game answers and lab arrivals
const rows2 = [
  gs.cleanEventRow({ game: 'rider', ev: 'leave', level: 'photon', value: 1, dur_s: 90, day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'rider', ev: 'leave', level: 'photon', value: 1, dur_s: 60, day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'rider', ev: 'leave', level: 'menu', value: 0, dur_s: 10, day: '2026-11-05' }, now),
  gs.cleanEventRow({ game: 'qubit-lab', ev: 'open', level: 'from:beamline', day: '2026-11-05' }, now),
];
const ing = gs.cleanQuizRows({ game: 'rider', day: '2026-11-05', src: 'ingame', answers: [{ q: 'q1', obj: 'o1', pick: 2, ok: true }] }, now);
const S2 = summ(rows2, [ing.quiz], [], 90, now);
check('summary maps where visits end and how far they got', S2.games.rider.quits.photon === 2 && S2.games.rider.quits.menu === 1 && S2.games.rider.completedPerVisit[1] === 2);
check('in-game answers count toward items but not debriefs', S2.quiz.rider.items.q1.correct === 1 && S2.quiz.rider.n === 0 && S2.quiz.rider.ingame === 1);
check('summary counts lab arrivals by source activity', S2.labFrom.beamline === 1);
check('items split in-game answers from debrief answers', S2.quiz.rider.items.q1.ingame.n === 1 && S2.quiz.rider.items.q1.ingame.correct === 1 && S.quiz.beamline.items.q1.ingame.n === 0);
const qi = kit.cleanQuiz('rider', { answers: [{ q: 'q1', obj: 'o1', pick: 2, ok: true }], src: 'ingame' }, ctx);
check('cleanQuiz keeps the in-game source', qi.src === 'ingame');

// nothing finer than the day: the collector's received column is a day too
check('collector stores the received day, not a time', /^\d{4}-\d{2}-\d{2}$/.test(rows[0][0]) && /^\d{4}-\d{2}-\d{2}$/.test(qz.quiz[0]));

// skipped questions are not wrong answers
const sk = kit.cleanQuiz('rider', { answers: [{ q: 'a', obj: 'o', pick: 1, ok: true }, { q: 'b', obj: 'o', pick: -1, ok: false }] }, ctx);
const skg = gs.cleanQuizRows({ game: 'rider', answers: [{ q: 'a', pick: 1, ok: true }, { q: 'b', pick: -1, ok: false }] }, now);
check('blank answers are dropped in the browser and the collector', sk.n === 1 && sk.score === 1 && skg.quiz[6] === 1);

// report, redesign brief, issue link and before/after (web/outreach/report.js)
const RP = require(path.join(root, 'web/outreach/report.js'));
const repS = Object.assign({}, sum, { since: '2026-08-07', until: '2026-11-05', byMonth: { '2026-10': { beamline: { opens: 50, minutes: 200, completes: 30, debriefs: 10, ingame: 5 }, hub: { opens: 99, minutes: 9, completes: 0, debriefs: 0, ingame: 0 } },
  '2026-11': { beamline: { opens: 30, minutes: 100, completes: 20, debriefs: 20, ingame: 2 } } }, codes: { FAIR: 12 }, codeTotals: { FAIR: { minutes: 90, completes: 4 } },
  codeQuiz: { FAIR: { n: 5, ingame: 1, avgScore: 0.6, avgFun: 4.4, avgLearned: 4 } }, labFrom: { beamline: 7 } });
repS.games = JSON.parse(JSON.stringify(sum.games)); repS.games.beamline.totalMinutes = 300; repS.games.beamline.completes = 51; repS.games.rider.totalMinutes = 60; repS.games.hub.totalMinutes = 600;
const NB = RP.numbers(repS, specs, { beamline: 'Beamline', rider: 'Rabi Rider' });
check('report numbers leave the hub out of activity totals', NB.visits === 100 && NB.hubVisits === 300 && NB.activities.length === 2 && NB.hours === 6 && NB.completes === 51, JSON.stringify([NB.visits, NB.hours]));
check('report numbers total answers, ratings, lab arrivals and months', NB.answers === 86 && NB.debriefs === 33 && NB.labArrivals === 7 && NB.months.length === 2 && NB.months[0].visits === 50 && NB.codes[0].minutes === 90);
const TX = RP.reportText(repS, specs, { beamline: 'Beamline' });
check('report text states the range and the caveats', /From Aug 7, 2026 to Nov 5, 2026/.test(TX) && /not unique people/.test(TX) && /lower bound/.test(TX) && !/DEMO/.test(TX));
check('report text labels demo data', /^\[DEMO DATA/.test(RP.reportText(Object.assign({}, repS, { demo: true }))));
const MC = RP.monthsCsv(repS, { beamline: 'Beamline' }).trim().split('\n');
check('CSV per game per month', MC[0] === 'month,game,title,visits,active_minutes,levels_completed,debriefs,ingame_answers' && MC.length === 4 && MC[1] === '2026-10,beamline,Beamline,50,200,30,10,5');
check('CSV per event code', RP.codesCsv(repS).trim().split('\n')[1] === 'FAIR,12,90,4,5,1,0.6,4.4,4');
const BR = RP.brief(repS, specs, { beamline: 'Beamline' }, 'beamline');
check('brief names the misconception, stops, ratings and experiments', /Redesign brief: Beamline/.test(BR.title) && /most-picked wrong answer “−x”/.test(BR.body) && /### Suggested next experiments\n1\. /.test(BR.body) && !/[Ww]ritten|free text/.test(BR.body), BR.body.slice(0, 200));
const big = RP.issueUrl(BR.title, BR.body + '\n' + 'x'.repeat(20000), 6000);
check('issue link stays under the limit and says it was truncated', big.truncated && big.url.length <= 6000 && /Truncated/.test(decodeURIComponent(big.url)) && /labels=feedback/.test(big.url));
check('short issue link is not truncated', RP.issueUrl('t', 'body').truncated === false);
const lv = (s, c) => ({ games: { beamline: { levels: { hard: { starts: s, completes: c } }, quizOpens: 40, leaves: 30, avgMinutes: 3 } }, quiz: { beamline: { n: 25, avgFun: 3.5, avgLearned: 3, items: { q3: item(40, 12, {}) } } } });
const CMP = RP.compare(lv(30, 6), lv(25, 15), { game: 'beamline', level: 'hard', objective: 'axis' }, specs);
const row = k => CMP.find(r => r.key === k);
check('before/after compares the level and the objective with n on each side', row('level').before.v === 0.2 && row('level').after.v === 0.6 && row('level').enough && row('correct').before.n === 40 && /phase/.test(row('correct').label));
check('before/after greys out rows with too few answers', !RP.compare(lv(30, 6), lv(5, 4), { game: 'beamline', level: 'hard' }, specs).find(r => r.key === 'level').enough);
const W = RP.windows('2026-10-20', '2026-11-05');
check('before/after windows are equal and adjacent', W.before.to === '2026-10-19' && W.after.from === '2026-10-20' && W.after.to === '2026-11-05' && W.before.from === '2026-10-03' && W.days === 17, JSON.stringify(W));

// flexible game fields: numbers, booleans and one-word labels only; never sentences or nested objects
const xe = kit.cleanEvent('beamline', 'fire', { level: 'half', theta_pi: 0.5, beam: 'x', hinted: true, note: 'my name is Jo',
  nested: { a: 1 }, BadKey: 1, list: [1, 2] }, { ...ctx, gv: '2026-11-05+abc1234' });
check('extra fields keep numbers, booleans and single-word labels, and drop text, objects and bad keys',
  xe.x && xe.x.theta_pi === 0.5 && xe.x.beam === 'x' && xe.x.hinted === true && !('note' in xe.x) && !('nested' in xe.x) &&
  !('BadKey' in xe.x) && !('list' in xe.x) && !('level' in xe.x) && xe.level === 'half', JSON.stringify(xe.x));
const many = {}; for (let i = 0; i < 20; i++) many['k' + i] = i;
check('at most 12 extra fields', Object.keys(kit.cleanExtra(many)).length === 12);
check('events and questions carry the page version', xe.gv === '2026-11-05+abc1234' &&
  kit.cleanQuiz('rider', { answers: [{ q: 'a', obj: 'o', pick: 0, ok: true }] }, { ...ctx, gv: '2026-11-05+abc1234' }).gv === '2026-11-05+abc1234' &&
  !('gv' in kit.cleanEvent('rider', 'open', {}, { ...ctx, gv: 'has space' })));
const xr = gs.cleanEventRow({ game: 'beamline', ev: 'fire', day: '2026-11-05', gv: '2026-11-05+abc1234', x: { theta_pi: 0.5, beam: 'x', note: 'my name is Jo' } }, now);
check('collector stores the version and the cleaned extra fields as JSON (no text)', xr[10] === '2026-11-05+abc1234' &&
  JSON.parse(xr[11]).theta_pi === 0.5 && !xr[11].includes('Jo'));
check('collector rows keep their old column positions', xr.length === 12 && xr[3] === 'fire' && xr[9] === 'desktop');
const recs = gs.rowsToRecords_('events', ['received', 'day', 'game', 'event', 'level', 'value', 'stars', 'dur_s', 'code', 'device', 'gv', 'extra'], [xr]);
check('export turns rows into JSON records with the extra fields parsed', recs[0].table === 'events' && recs[0].extra.beam === 'x' &&
  recs[0].gv === '2026-11-05+abc1234' && !('received' in recs[0]) && !('code' in recs[0]));

// ── Anonymity checks ─────────────────────────────────────────────────────────────────────────────────
// These pin exactly what is sent and stored, so nothing that could identify a person can slip in. If one fails,
// a change is collecting something new: keep every record anonymous and update web/privacy.html to match.
const fs = require('fs');
const EVENT_KEYS = ['game', 'ev', 'day', 'dev', 'level', 'value', 'stars', 'dur_s', 'x', 'code', 'gv'];
const QUIZ_KEYS = ['kind', 'game', 'day', 'dev', 'answers', 'score', 'n', 'fun', 'learned', 'src', 'code', 'gv'];
const ANSWER_KEYS = ['q', 'obj', 'pick', 'ok'];
const kitchen = { level: 'a', value: 1, stars: 3, dur_s: 9, theta: 1, name: 'Jo Smith', email: 'a@b.co', ip: '1.2.3.4', id: 'u-123' };
const pe = kit.cleanEvent('beamline', 'fire', kitchen, { day: '2026-11-05', dev: 'desktop', code: 'X1', gv: 'v1', ip: '1.2.3.4', uid: 'u1' });
check('anonymous: an event carries only the documented fields', Object.keys(pe).every(k => EVENT_KEYS.includes(k)), Object.keys(pe).join(','));
check('anonymous: no name, email, IP or id survives in an event', !/Jo Smith|a@b\.co|1\.2\.3\.4/.test(JSON.stringify(pe)));
const pq = kit.cleanQuiz('rider', { answers: [{ q: 'a', obj: 'o', pick: 0, ok: true, name: 'Jo' }], fun: 5, learned: 4, txt_learned: 'Jo Smith', email: 'a@b.co' },
  { day: '2026-11-05', dev: 'touch', code: 'X1', gv: 'v1' });
check('anonymous: a question record carries only the documented fields', Object.keys(pq).every(k => QUIZ_KEYS.includes(k)) &&
  pq.answers.every(a => Object.keys(a).every(k => ANSWER_KEYS.includes(k))), Object.keys(pq).join(','));
check('anonymous: the collector stores exactly the documented columns', JSON.stringify(gs.TABS.events) ===
  JSON.stringify(['received', 'day', 'game', 'event', 'level', 'value', 'stars', 'dur_s', 'code', 'device', 'gv', 'extra']) &&
  JSON.stringify(gs.TABS.quiz) === JSON.stringify(['received', 'day', 'game', 'code', 'device', 'score', 'n', 'fun', 'learned', 'answers', 'source', 'gv']));
check('anonymous: the collector writes no free text, whatever a client sends', gs.cleanQuizRows({ game: 'rider', answers: [{ q: 'a', pick: 0, ok: true }],
  txt_learned: 'Jo Smith', txt_confusing: 'a@b.co' }, now).feedback === null);
const kitSrc = fs.readFileSync(path.join(root, 'web/shared/outreach.js'), 'utf8');
check('anonymous: the browser kit has no text boxes, cookies or device ids', !/el\('textarea'|type:\s*'text'|document\.cookie|navigator\.userAgent|deviceMemory|getBattery/.test(kitSrc));
const xr2 = gs.cleanEventRow({ game: 'beamline', ev: 'fire', x: { user_id: 'u42', ip: 'abc', theta: 1, phone: 'x', tag: '192.168.0.1', ref: '6035550199' } }, now);
check('anonymous: identifier-like fields and values are refused by the collector too', xr2[11] === JSON.stringify({ theta: 1 }), xr2[11]);

// manifest ids are valid collector ids and unique
check('manifest ids are valid and unique', GAMES.every(g => /^[a-z0-9-]{1,32}$/.test(g.id)) && new Set(GAMES.map(g => g.id)).size === GAMES.length);

// test traffic and page versions
check('localhost, 127.x, ::1, .local and automated browsers are test hosts', ['localhost', '127.0.0.1', '[::1]', 'mac.local', ''].every(h => kit.isTestHost(h, false)) && kit.isTestHost('mvwf.github.io', true));
check('the published site is not a test host', !kit.isTestHost('mvwf.github.io', false) && !kit.isTestHost('example.org', undefined));
{
  const now2 = new Date('2026-11-07T12:00:00Z');
  const ev = [gs.cleanEventRow({ game: 'rider', ev: 'open', day: '2026-11-07', gv: '2026-11-05+f175c6a8' }, now2),
    gs.cleanEventRow({ game: 'rider', ev: 'leave', dur_s: 90, day: '2026-11-07', gv: '2026-11-05+f175c6a8' }, now2),
    gs.cleanEventRow({ game: 'rider', ev: 'open', day: '2026-11-07', gv: '2026-11-07+abc1234' }, now2),
    gs.cleanEventRow({ game: 'rider', ev: 'open', day: '2026-11-07' }, now2)];               // no version: a local copy
  const qv = [gs.cleanQuizRows({ game: 'rider', day: '2026-11-07', gv: '2026-11-07+abc1234', answers: [{ q: 'a', obj: 'o', pick: 0, ok: true }, { q: 'b', obj: 'o', pick: 1, ok: false }] }, now2).quiz];
  const SV = gs.summarize(ev, qv, [], 30, now2), R = SV.games.rider;
  check('summary leaves out rows with no page version, and counts them', R.opens === 2 && SV.unversioned.opens === 1 && !SV.unversioned.included);
  check('summary splits each game by page version', R.versions['2026-11-05+f175c6a8'].opens === 1 && R.versions['2026-11-05+f175c6a8'].avgMinutes === 1.5 &&
    R.versions['2026-11-07+abc1234'].opens === 1 && R.versions['2026-11-07+abc1234'].answered === 2 && R.versions['2026-11-07+abc1234'].correct === 1 && !R.versions.unversioned);
  const SD = gs.summarize(ev, qv, [], 30, now2, { dev: '1' });
  check('dev: 1 includes unversioned rows under their own key', SD.games.rider.opens === 3 && SD.games.rider.versions.unversioned.opens === 1);
}
// the debrief picks a few questions, spread over objectives
{
  const items = [['a', 'x'], ['b', 'x'], ['c', 'y'], ['d', 'z'], ['e', 'z'], ['f', 'w']].map(([id, objective]) => ({ id, objective }));
  let seed = 7; const R = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const p3 = kit.pickQuiz(items, 3, new Set(), R);
  check('debrief asks 3 questions from 3 different objectives', p3.length === 3 && new Set(p3.map(q => q.objective)).size === 3);
  check('debrief skips questions already answered', kit.pickQuiz(items, 6, new Set(['a', 'b']), R).every(q => q.id !== 'a' && q.id !== 'b') && kit.pickQuiz(items, 10, new Set(), R).length === 6);
}

// ---- code designs for the frontier board ----
{
  const dctx = { day: '2026-11-07', dev: 'desktop', gv: '2026-11-07+abc1234' };
  const good = { mission: 'grid-5x5', family: 'lattice', n: 25, k: 1, d: 5, dExact: true, score: 1.000049, spec: '1.1;1.2|Z0,1,2,3', name: 'Jo', note: 'hello world' };
  const cd = kit.cleanDesign(good, dctx);
  check('cleanDesign keeps a good record, rounds the score and drops other fields', cd && cd.n === 25 && cd.d === 5 && cd.dExact === true && cd.score === 1 && cd.gv === dctx.gv && !('name' in cd) && !('note' in cd));
  const bad = [{ mission: 'Grid 5' }, { mission: 'x'.repeat(33) }, { family: 'color' }, { n: 0 }, { n: 2.5 }, { n: 2001 }, { k: 26 }, { k: -1 }, { d: 0 }, { d: 201 }, { d: undefined },
    { score: -1 }, { score: Infinity }, { score: 2e6 }, { spec: 'has space' }, { spec: '<script>' }, { spec: '' }, { spec: 'x'.repeat(2001) }, { spec: 'a@b.co' }];
  const rejected = bad.filter(b => kit.cleanDesign(Object.assign({}, good, b), dctx) === null).length;
  check(`cleanDesign rejects bad mission, family, ranges and spec characters (${rejected}/${bad.length})`, rejected === bad.length);
  check('cleanDesign allows no d when k = 0', kit.cleanDesign(Object.assign({}, good, { k: 0, d: undefined }), dctx) !== null && !('d' in kit.cleanDesign(Object.assign({}, good, { k: 0 }), dctx)));
  const now3 = new Date('2026-11-07T12:00:00Z');
  check('collector design rows reject what the page rejects', bad.every(b => gs.cleanDesignRow_(Object.assign({}, good, b), now3) === null) && gs.cleanDesignRow_(good, now3) !== null);
  check('collector design row stores no free text', !JSON.stringify(gs.cleanDesignRow_(good, now3)).includes('hello') && gs.TABS.designs.length === gs.cleanDesignRow_(good, now3).length);
  // dedup, ordering, top 25, unversioned exclusion
  const row = (o, day) => gs.cleanDesignRow_(Object.assign({}, good, { day: day || '2026-11-07', gv: dctx.gv }, o), now3);
  const rows = [row({ spec: 'A', score: 1 }, '2026-11-06'), row({ spec: 'A', score: 1 }, '2026-11-05'), row({ spec: 'A', score: 1 }),
    row({ spec: 'B', score: 1.29, d: 3 }), row({ spec: 'C', score: 1.29, d: 5 }), row({ spec: 'D', score: 1.29, d: 5 }, '2026-11-04'),
    row({ spec: 'E', score: 9, gv: '' }), row({ spec: 'F', score: 9, mission: 'other' })];
  for (let i = 0; i < 40; i++) rows.push(row({ spec: 'Z' + i, score: 0.1 + i / 1000 }));
  const B = gs.frontier_(rows, 'grid-5x5', {});
  check('board: best score first, then larger d, then the earliest day', B[0].spec === 'D' && B[1].spec === 'C' && B[2].spec === 'B' && B[3].spec === 'A', B.slice(0, 4).map(x => x.spec).join(','));
  check('board: duplicates merged with a count and the earliest day', B[3].count === 3 && B[3].day === '2026-11-05');
  check('board: top 25 only, one mission only', B.length === 25 && B.every(x => x.spec !== 'F'));
  check('board: rows with no page version are left out (dev includes them)', B.every(x => x.spec !== 'E') && gs.frontier_(rows, 'grid-5x5', { dev: true })[0].spec === 'E');
  const SD = gs.summarize([], [], [], 30, now3, {}, rows);
  check('summary counts design submissions per mission (versioned only)', SD.designs['grid-5x5'] === 46 && SD.designs.other === 1, JSON.stringify(SD.designs));
}

// ---- shared effects (web/shared/fx.js): frame pacing and blank-canvas detection ----
{
  const fx = require(path.join(root, 'web/shared/fx.js'));
  check('fx: first frame is always due, a 30 fps cap skips a 60 Hz frame and takes the next', fx.frameDue(1000, null, 30) && !fx.frameDue(1016.7, 1000, 30) && fx.frameDue(1033.4, 1000, 30) && fx.frameDue(1001, 1000, 0));
  check('fx: dt is seconds, starts at 0 and is capped after a pause', fx.frameDt(5000, null) === 0 && Math.abs(fx.frameDt(1016, 1000) - 0.016) < 1e-12 && fx.frameDt(9000, 1000) === 0.1 && fx.frameDt(9000, 1000, 0.5) === 0.5 && fx.frameDt(900, 1000) === 0);
  const img = (w, h, f) => { const d = new Uint8ClampedArray(w * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d.set(f(x, y), 4 * (y * w + x)); return d; };
  const black = img(100, 60, () => [0, 0, 0, 255]);
  const playhead = img(100, 60, x => (x === 40 ? [255, 255, 255, 255] : [0, 0, 0, 255]));
  const noisy = img(100, 60, (x, y) => [(x * 7 + y * 3) % 5, (x + y) % 6, 0, 255]);              // fingerprint-style ±few levels
  const plot = img(100, 60, (x, y) => [(x * 2.5) | 0, (y * 4) | 0, 128, 255]);
  const empty = img(100, 60, () => [0, 0, 0, 0]);
  check('fx: an all-black plot is blank, even with a playhead line', fx.isBlankPixels(black) && fx.isBlankPixels(playhead));
  check('fx: faint noise over black is still blank', fx.isBlankPixels(noisy));
  check('fx: a real picture is not blank', !fx.isBlankPixels(plot) && fx.dominantColor(plot).fraction < 0.2);
  check('fx: a transparent canvas is blank, and no pixels at all is blank', fx.isBlankPixels(empty) && fx.isBlankPixels(new Uint8ClampedArray(0)));
  const tone = a => Float32Array.from({ length: 4800 }, (_, i) => a * Math.sin(2 * Math.PI * 440 * i / 48000));
  const gq = fx.normGain(tone(0.01)), gl = fx.normGain(tone(0.9)), gc = fx.normGain(tone(0.01).map((v, i) => (i === 7 ? 0.5 : v)));
  check('audio: a quiet tone is raised to rms 0.2 and a loud one lowered', Math.abs(gq * 0.01 / Math.SQRT2 - 0.2) < 1e-3 && gl < 1 && Math.abs(gl * 0.9 / Math.SQRT2 - 0.2) < 1e-3, `${gq} ${gl}`);
  check('audio: one click caps the gain at peak 1.5, and the gain never passes max', Math.abs(gc * 0.5 - 1.5) < 1e-6 && fx.normGain(tone(1e-4)) === 30 && fx.normGain(tone(1e-4), { max: 5 }) === 5);
  check('audio: silence and no samples give 1', fx.normGain(new Float32Array(100)) === 1 && fx.normGain(null) === 1 && fx.normGain([NaN, NaN]) === 1);
  check('fx: dominantColor reports the colour and samples with a step', fx.dominantColor(black).rgba.join() === '0,0,0,255' && fx.dominantColor(black, 10).n === 600);
}

// script errors: where, never what (js_error carries a site file name, a line and a kind, and nothing else)
{
  const B = 'https://mvwf.github.io/qublitz/', W = kit.jsErrorWhere;
  const w1 = W(B + 'courses/engs23/spectrogram.html?rec=gong&N=4096#top', 812, 'error', B);
  check('js_error: a site file keeps only its own name, the line and the kind', JSON.stringify(w1) === JSON.stringify({ file: 'spectrogram.html', kind: 'error', line: 812 }), JSON.stringify(w1));
  check('js_error: the query, hash and folders never travel', !/rec=|gong|#|courses|engs23|https/.test(JSON.stringify(w1)));
  check('js_error: a file that is not the site\'s is "other", with no line', JSON.stringify(W('chrome-extension://abcdef/inject.js', 3, 'error', B)) === JSON.stringify({ file: 'other', kind: 'error' }) &&
    W('https://evil.example/qublitz/x.js', 3, 'error', B).file === 'other' && W('', 0, 'error', B).file === 'other' && W(B + 'x.js', 3, 'error', '').file === 'other');
  check('js_error: odd names and lines are dropped', W(B + 'shared/' + 'a'.repeat(60) + '.js', 2, 'error', B).file === 'other' && W(B + 'shared/a b.js', 2, 'error', B).file === 'other' &&
    W(B + 'data.json', 2, 'error', B).file === 'other' && !('line' in W(B + 'x.js', -4, 'error', B)) && !('line' in W(B + 'x.js', 2.5, 'error', B)) && !('line' in W(B + 'x.js', 1e7, 'error', B)));
  check('js_error: the kind is error or rejection, nothing else', W(B + 'x.js', 1, 'rejection', B).kind === 'rejection' && W(B + 'x.js', 1, 'Uncaught TypeError: name Jo', B).kind === 'error');
  check('js_error: the site root reads as index.html', W(B, 9, 'error', B).file === 'index.html');
  const st = kit.stackTop('TypeError: Cannot read properties of undefined (reading \'0\')\n    at inferno (' + B + 'courses/engs23/spectrogram.html:260:14)\n    at draw (' + B + 'courses/engs23/spectrogram.html:470:9)');
  check('js_error: a rejection is placed by the top of its stack (Chrome)', st.url === B + 'courses/engs23/spectrogram.html' && st.line === 260, JSON.stringify(st));
  const sf = kit.stackTop('draw@' + B + 'courses/engs23/drum-engine.js:40:3\n@' + B + 'x.js:1:1');
  check('js_error: and the same in Firefox and Safari', sf.url === B + 'courses/engs23/drum-engine.js' && sf.line === 40 && kit.stackTop(undefined).url === '' && kit.stackTop('no frames').line === 0);
  const ce = kit.cleanEvent('spectrogram', 'js_error', Object.assign({ depth: 'student' }, w1), ctx);
  check('js_error: the event sends file, line and kind as one-word fields', ce.x.file === 'spectrogram.html' && ce.x.line === 812 && ce.x.kind === 'error' && Object.keys(ce.x).sort().join() === 'depth,file,kind,line', JSON.stringify(ce.x));
  const jr = gs.cleanEventRow({ game: 'spectrogram', ev: 'js_error', day: '2026-12-02', gv: 'v1', x: { file: 'spectrogram.html', line: 812, kind: 'error' } }, now);
  const jx = gs.cleanEventRow({ game: 'spectrogram', ev: 'js_error', day: '2026-12-02', gv: 'v1', x: { file: '../../a b.html', line: 1.5, kind: 'Cannot read x', depth: 'student' } }, now);
  const jo = gs.cleanEventRow({ game: 'spectrogram', ev: 'js_error', day: '2026-12-02', gv: 'v1', x: { file: 'other', line: 77, kind: 'rejection' } }, now);
  check('js_error: the collector stores file, line and kind', JSON.stringify(JSON.parse(jr[11])) === JSON.stringify({ file: 'spectrogram.html', line: 812, kind: 'error' }), jr[11]);
  check('js_error: the collector drops a bad file, line or kind, and the line of "other"', jx[11] === JSON.stringify({ depth: 'student' }) && jo[11] === JSON.stringify({ file: 'other', kind: 'rejection' }), jx[11] + ' ' + jo[11]);
  const old = gs.cleanEventRow({ game: 'spectrogram', ev: 'js_error', day: '2026-12-02', gv: 'v1' }, now);
  const SJ = gs.summarize([jr, jr, jo, old, gs.cleanEventRow({ game: 'drum', ev: 'js_error', day: '2026-12-02', gv: 'v1', x: { file: 'drum-head.html', line: 5, kind: 'rejection' } }, now)], [], [], 30, now, { from: '2026-12-01' });
  const JS = SJ.games.spectrogram.jsErrors;
  check('js_error: the summary counts loads per file, line and kind, most first', SJ.games.spectrogram.events.js_error === 4 && JS.length === 2 &&
    JS[0].file === 'spectrogram.html' && JS[0].line === 812 && JS[0].kind === 'error' && JS[0].n === 2 && JS[1].file === 'other' && JS[1].line === 0 && JS[1].n === 1 &&
    SJ.games.drum.jsErrors[0].kind === 'rejection', JSON.stringify(JS));
  check('js_error: games with no placed errors have no jsErrors', !('jsErrors' in (SJ.games.spectrogram && summ([gs.cleanEventRow({ game: 'rider', ev: 'open' }, now)], [], [], 30, now).games.rider)));
}

console.log(fails ? `\n${fails} check(s) failed` : '\nall checks passed');
process.exit(fails ? 1 : 0);
