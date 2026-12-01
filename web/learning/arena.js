/* arena.js: learning material for QuBlitz Arena (Photon Duel). The game is vendored byte-for-byte
 * (pages/_assets/quantum_chess.html); .github/workflows/pages.yml appends the outreach kit and this file to the
 * site's copy (qublitz/arena.html). The game's hub reads QL.spec to show "WHAT YOU'LL LEARN", the debrief
 * button and a lab link; the duel reports start / win / lose / level_complete / mode through QL.event, sets
 * QL.context (menu, mission n or free round n, brief / playing / paused / debrief), and between rounds asks one
 * `game` item at a time as a checkpoint: the short choices float in the arena as targets you shoot (QL.answer).
 * Each item's `game` block is the short in-game form; its choices keep the same order as `choices`. `game.line` is
 * the explanation the game draws after an answer (up to four lines), and `game.why[i]` says why choice i is wrong;
 * both are shown by the site's "Why" card at the end of this file.
 *
 * Physics notes (checked against the game's DuelCore): P(1) = (1 - z)/2 with z = +1 at |0>; beams are exact
 * rotations; T1/T2 are the exact Lindblad step (relaxation toward |0>); the coupler is a CNOT on a 4x4 density
 * matrix. Game rules, not physics: the 10 degree eigenstate tolerance, the 20 s window in mission 2 and the
 * 2.5 s Zeno freeze after two duds.
 */
if (window.QL) QL.learning({
  id: 'arena',
  title: 'QuBlitz Arena',
  tagline: 'A top-down laser duel where your opponent\'s health bar is their qubit.',
  fun: 'It plays like an arcade laser duel, but every hit is a real rotation of a qubit and every win is a ' +
       'Born-rule roll, so the quantum rules are the tactics.',
  objectives: [
    { id: 'born', text: '<b>Born rule:</b> predict your MEASURE win chance from P(1), and what a miss does to the qubit.' },
    { id: 'rotate', text: '<b>Rotations:</b> choose the charge (pulse area θ) that gives the best odds from a given state.' },
    { id: 'decohere', text: '<b>Decoherence:</b> explain why a mixed state cannot be rotated past P(1) = (1 + |r|)/2, and why T₁ pulls a charged qubit back to |0⟩.' },
    { id: 'eigen', text: '<b>Eigenstates:</b> identify when a beam does nothing (a state on the beam\'s own axis) and what moves it instead.' },
    { id: 'entangle', text: '<b>Entanglement:</b> explain why the CNOT coupler needs a control in superposition, how one MEASURE collapses both qubits, and why the link cannot send a signal.' },
    { id: 'zeno', text: '<b>Zeno effect:</b> relate frequent measurement to a qubit that stays near |0⟩, and tell the physics apart from the game\'s freeze rule.' },
  ],
  howTo: [
    'Press any key to skip the intro. New players: choose <b>DUEL TRAINING</b> and fly mission 1. For a best-of-3 match, choose <b>PHOTON DUEL</b>.',
    'Move with <b>WASD</b>. Aim with the mouse (or the arrow keys).',
    'Hold <b>SHIFT</b> or the left mouse button to charge a beam, then release to fire. A full charge is a π-pulse; the green mark on the charge bar shows the best charge for Sage\'s current state.',
    'Press <b>SPACE</b> to MEASURE Sage: you win the round with probability P(1). A miss resets Sage to |0⟩, and MEASURE needs 6 s to recharge.',
    'Defend yourself: hold <b>F</b> or the right mouse button to pulse your own qubit, or fly into a hotspot to shed charge. <b>1 / 2 / 3</b> pick the X, Y or T beam, <b>E</b> fires the entangling coupler, <b>ESC</b> pauses.',
    'Between rounds and after a mission clear you may get one checkpoint question: shoot the answer you think is right (or press 1 to 4), or press <b>ESC</b> to skip.',
  ],
  goals: [
    'Clear the seven training missions: each refuses the win until you use its concept. Stars: one for a clear, two under par time, three under par time and par shots.',
    'Then win a best-of-3 free duel against Sage (Cadet, Duelist or Decoherent Menace).',
  ],
  quiz: [
    { id: 'born-70', objective: 'born',
      q: 'The HUD says your win chance on Sage is 70%. You press MEASURE. What happens?',
      choices: [
        'You win the round 70% of the time; otherwise Sage collapses to |0⟩ and you have to rotate it up again',
        'You always win, because 70% is more than half',
        'Sage loses 70% of its health, and a second MEASURE finishes it',
        'If you miss, Sage is left at 30%, so you measure again right away',
      ],
      answer: 0,
      game: { q: 'Your win chance on Sage reads 70%. You press MEASURE. What happens?',
              choices: ['You win 70% of the time; a miss resets Sage to |0⟩', 'You always win: 70% is more than half', 'Sage loses 70% of its health', 'A miss leaves Sage at 30%'],
              line: 'Born rule: MEASURE gives |1⟩ with probability P(1) = 0.7, so you win about 7 times in 10. A miss collapses Sage to |0⟩, and you rotate it up again.',
              why: [null, 'MEASURE is one random draw, not a vote. 70% means about 7 wins in 10 tries, and 3 misses.',
                'The qubit is not a health bar that drains. One MEASURE gives |1⟩ (you win) or |0⟩ (a miss), nothing in between.',
                'A measurement collapses the state. After a miss Sage is exactly |0⟩, with P(1) = 0, not 30%.'] },
      explain: 'Born rule: the outcome is |1⟩ with probability P(1) = 0.7. A measurement also collapses the state, so a miss leaves Sage at |0⟩ (P(1) = 0), not at 30%.' },
    { id: 'rotate-equator', objective: 'rotate',
      q: 'Sage starts at |0⟩. Your X half-charge (π/2) puts it on the equator at P(1) = 50%. Which next X charge gives the best MEASURE odds?',
      choices: [
        'A full charge (π): a bigger pulse is always better',
        'Another half-charge (π/2), which finishes the turn to |1⟩',
        'A quarter charge (π/4): P(1) grows by 25% per quarter charge',
        'It does not matter: from 50% every charge lands at the same odds',
      ],
      answer: 1,
      game: { q: 'Your X half-charge (π/2) put Sage on the equator at 50%. Which next X charge gives the best odds?',
              choices: ['A full charge (π)', 'Another half-charge (π/2)', 'A quarter charge: +25% each', 'Any charge: all the same'],
              line: 'Turns about one axis add: π/2 + π/2 = π, and P(1) = sin²(θ/2) = 1 at θ = π. A full π from the equator overshoots to 3π/2, back at 50%.',
              why: ['From the equator a π turn swings Sage past |1⟩ and back down to the equator (3π/2 in total), still 50%.', null,
                'P(1) = sin²(θ/2) is not a straight line in θ. A quarter charge from the equator gives θ = 3π/4 and P(1) = 85%, not 75%, and it is not the best.',
                'Turns about the same axis add, so the charge matters. π/2 more reaches θ = π and 100%, a full π lands back at 50%.'] },
      explain: 'Pulses about the same axis add their angles, and from |0⟩ a total angle θ gives P(1) = sin²(θ/2), not a straight line. π/2 + π/2 = π gives 100%. A full π from the equator swings it to the other side of the equator (3π/2 in total), back at 50%.' },
    { id: 'decohere-ceiling', objective: 'decohere',
      q: 'Sage drifted through a hotspot, and its Bloch vector shrank to length |r| = 0.6. What is the best MEASURE chance any X or Y pulse can give you now?',
      choices: [
        '100%: a rotation can always reach |1⟩',
        '80%',
        '60%, the length of the vector',
        '30%',
      ],
      answer: 1,
      game: { q: 'A hotspot shrank Sage\'s Bloch vector to length |r| = 0.6. What is the best MEASURE chance any pulse can give?',
              choices: ['100%', '80%', '60%', '30%'],
              line: 'A rotation turns the Bloch vector but cannot lengthen it, so the lowest z is −|r| = −0.6, and P(1) = (1 − z)/2 = (1 + 0.6)/2 = 80%.',
              why: ['A rotation cannot make the vector longer. Length 0.6 reaches z = −0.6 at most, not −1, so 100% is out of reach.', null,
                '0.6 is the length, but P(1) = (1 − z)/2. The best z is −0.6, which gives (1 + 0.6)/2 = 80%.',
                'The best z is −0.6, which gives P(1) = (1 + 0.6)/2 = 80%. 30% is half the length, which is not P(1).'] },
      explain: 'A rotation turns the vector but cannot make it longer. P(1) = (1 − z)/2 and the lowest z it can reach is −|r|, so the ceiling is (1 + 0.6)/2 = 80%. Hotspots shrink the vector fast (short T₂), and their short T₁ also pulls it toward |0⟩, which is why they are a hiding place when you are charged.' },
    { id: 'eigen-plus', objective: 'eigen',
      q: 'Sage parks on the +x axis of its Bloch sphere (the state |+⟩), and your X-beam bounces off with EIGENSTATE! Why, and what works instead?',
      choices: [
        'A rotation about x leaves a state on the x axis where it is; a Y-beam or a T-phase moves it off',
        '|+⟩ is already all |1⟩, so there is nothing left to rotate',
        '|+⟩ is a fully mixed state, so no pulse can move it',
        'Sage picked up a shield power-up; wait for it to wear off',
      ],
      answer: 0,
      game: { q: 'Sage parks at |+⟩ (the +x axis) and your X-beam bounces off. Why?',
              choices: ['An X turn leaves the x axis in place: use Y or T', '|+⟩ is already all |1⟩', '|+⟩ is fully mixed', 'Sage has a shield power-up'],
              line: '|+⟩ lies on the x axis, and a turn about x leaves its own axis in place, so the X-beam does nothing. A Y-beam or a T-phase turns about another axis and moves it.',
              why: [null, '|+⟩ is on the equator, with P(1) = 50%. It is half |1⟩, not all of it.',
                '|+⟩ is a pure state, a full-length vector on the +x axis. A mixed state would be a shorter vector, and a pulse could still turn it.',
                'There is no shield. A rotation about x leaves any state on the x axis where it is (an eigenstate of X).'] },
      explain: '|+⟩ is an eigenstate of X: an X rotation only changes its overall phase, so P(1) stays at 50%. A rotation about another axis (Y) or the T-phase (π/4 about z) moves it. The game blocks anything within 10° of the axis; a real state that close would move a little.' },
    { id: 'entangle-cnot', objective: 'entangle',
      q: 'You sit at |0⟩ and fire the coupler (E, a CNOT with your qubit as the control) at Sage, which is also at |0⟩. What happens?',
      choices: [
        'Nothing: a control at |0⟩ leaves the target alone. Get into superposition first (about π/2), then the CNOT makes an entangled pair',
        'You become entangled, and both qubits read 50%',
        'Sage\'s qubit flips to |1⟩',
        'Your qubit flips to |1⟩',
      ],
      answer: 0,
      game: { q: 'You and Sage are both at |0⟩. You fire the CNOT coupler (E). What happens?',
              choices: ['Nothing: your control is at |0⟩', 'You are entangled, both at 50%', 'Sage flips to |1⟩', 'You flip to |1⟩'],
              line: 'A CNOT flips the target only on the control\'s |1⟩ part. Your control is |0⟩, so nothing happens. Get to about π/2 first, then the CNOT makes (|00⟩ + |11⟩)/√2.',
              why: [null, 'Entanglement needs the control in superposition. From |0⟩|0⟩ the CNOT gives |0⟩|0⟩ again, a plain product state.',
                'A CNOT flips the target only when the control is |1⟩, and yours is |0⟩.',
                'A CNOT never flips its control. It flips the target, and only when the control is |1⟩.'] },
      explain: 'A CNOT flips the target only on the control\'s |1⟩ part. From |1⟩ it simply flips Sage (no entanglement). From |+⟩|0⟩ it makes (|00⟩ + |11⟩)/√2: one MEASURE then collapses both to the same result. Pulsing one half still cannot change the other half\'s odds (no signalling); it only swaps MATCH and OPPOSITE.' },
    { id: 'zeno-cage', objective: 'zeno',
      q: 'In THE ZENO CAGE, Sage is driven so its P(1) climbs as sin²(Ωt/2). Why does measuring it early and often keep it near |0⟩?',
      choices: [
        'Each miss collapses it to |0⟩, and from |0⟩ the climb starts slowly (P(1) ≈ (Ωt/2)² at first), so frequent resets keep it low',
        'Each MEASURE adds extra T₁ decay to Sage, which pulls it down',
        'Two measurements freeze any real qubit for 2.5 s',
        'It does not: P(1) climbs at a fixed rate whatever you do',
      ],
      answer: 0,
      game: { q: 'Sage is driven up as sin²(Ωt/2). Why does measuring it early and often keep it near |0⟩?',
              choices: ['Each miss resets it, and the climb starts slowly (∝ t²)', 'Each MEASURE adds T₁ decay', 'Real qubits freeze for 2.5 s', 'It does not help at all'],
              line: 'Each miss resets Sage to |0⟩, and from there P(1) ≈ (Ωt/2)² grows slowly at first, so frequent checks keep it low. That is the Zeno effect. The 2.5 s freeze is only a game rule.',
              why: [null, 'A measurement does not add T₁ decay. It projects the state onto |0⟩ or |1⟩, and a miss puts Sage back at |0⟩.',
                'The 2.5 s freeze is a game rule standing in for measuring nonstop. A real qubit is not frozen for a set time.',
                'It does help. P(1) ≈ (Ωt/2)² starts slowly, so each early miss resets Sage before P(1) can grow.'] },
      explain: 'That slow, quadratic start is the real quantum Zeno effect: measure N times within a fixed time and the chance of ever finding |1⟩ shrinks toward zero as N grows. The 2.5 s freeze after two misses in 4 s is a game rule standing in for measuring nonstop; a real qubit is not frozen for a set time.' },
  ],
});

// Site-copy fix for the Mission 1 card (ENGS 23 class feedback). The card shows the mission's `win` line followed
// by the debrief's concept line, and for Mission 1 both said the Born rule sentence, so the card repeated itself.
// The game is vendored byte-for-byte, so the line is replaced here, in the site's copy only. The guard matches the
// vendored text exactly, so this does nothing once the game repo changes the line and it is re-vendored.
(function () {
  const M = window.DuelCore && Array.isArray(window.DuelCore.DUEL_MISSIONS) ? window.DuelCore.DUEL_MISSIONS[0] : null;
  if (M && M.id === 0 && M.win === 'Born rule: the probability you read on the HUD is the probability you got.')
    M.win = 'Rotate, then measure: you turned Sage toward |1⟩, and the MEASURE found it there.';
})();

// "Why" card for the checkpoints between missions (ENGS 23 class feedback, Arena P1: students felt they were guessing
// at the checkpoints). The vendored game draws only the item's one-line game.line on the canvas, so the site's copy
// adds a card over the bottom of the arena when a checkpoint is answered: right or not, the full explanation, and
// for a wrong pick the reason that choice fails (game.why). It stays through the next mission's brief, so there is
// time to read it, and goes when play starts or on ✕. Nothing here touches the game's state or its timing.
(function () {
  const Q = window.QL;
  if (!Q || typeof Q.answer !== 'function' || !Q.spec || typeof document === 'undefined') return;
  const wrap = document.getElementById('canvas-wrap'); if (!wrap) return;
  const css = document.createElement('style');
  css.textContent = '.ql-cpwhy{position:absolute;left:5%;right:5%;bottom:calc(var(--hub-reserve-h, 0px) + 14%);z-index:5;line-height:1.45;'
    + 'font:14px/1.45 Helvetica,Arial,sans-serif;color:#e8ecff;background:rgba(8,10,24,.94);border:1px solid #8b7dff;border-radius:8px;'
    + 'padding:10px 34px 10px 14px;box-shadow:0 6px 24px rgba(0,0,0,.5);pointer-events:none;max-height:45%;overflow:auto}'
    + '.ql-cpwhy b.ok{color:#3fe08a}.ql-cpwhy b.no{color:#ffb0bd}.ql-cpwhy p{margin:4px 0 0}.ql-cpwhy .nope{color:#ffd0d8}'
    + '.ql-cpwhy button{pointer-events:auto;position:absolute;top:6px;right:6px;font:14px Helvetica,Arial,sans-serif;background:none;'
    + 'color:#aeb8e6;border:1px solid rgba(174,184,230,.4);border-radius:5px;padding:0 7px;cursor:pointer}'
    + '@media (max-width:600px){.ql-cpwhy{font-size:12.5px;bottom:8%;left:2%;right:2%}}'
    // with room beside the board, the card sits to its right, so it hides none of the answer targets
    + '@media (min-width:1200px){.ql-cpwhy{left:calc(100% + 14px);right:auto;top:18%;bottom:auto;max-height:none;'
    + 'width:min(340px, calc((100vw - 100%) / 2 - 30px))}}';
  document.head.appendChild(css);
  let card = null, step = null;
  const hide = () => { if (card) { card.remove(); card = null; } };
  const strip = h => String(h).replace(/<[^>]*>/g, '');
  function show(item, pick, ok) {
    hide();
    const g = item.game || {}, labels = g.choices || item.choices || [], why = Array.isArray(g.why) ? g.why[pick] : null;
    card = document.createElement('div'); card.className = 'ql-cpwhy'; card.setAttribute('role', 'status');
    const head = document.createElement('div');
    head.innerHTML = ok ? '<b class="ok">✓ Right. Why it works:</b>' : '<b class="no">Not quite.</b> The answer is "<b>' + strip(labels[item.answer] || '') + '</b>".';
    card.appendChild(head);
    if (!ok && why) { const n = document.createElement('p'); n.className = 'nope'; n.textContent = 'Why not "' + strip(labels[pick] || '') + '": ' + why; card.appendChild(n); }
    const e = document.createElement('p'); e.innerHTML = item.explain || g.line || ''; card.appendChild(e);
    const x = document.createElement('button'); x.type = 'button'; x.textContent = '✕'; x.setAttribute('aria-label', 'Close the explanation');
    x.addEventListener('click', ev => { ev.stopPropagation(); hide(); }); card.appendChild(x);
    wrap.appendChild(card);
  }
  const answer = Q.answer;
  Q.answer = function (id, pick) {
    const res = answer.apply(this, arguments);
    try {
      const item = (Q.spec.quiz || []).find(q => q.id === id);
      const D = window.DUEL, inCp = D && D.state ? !!D.state.cp : step === 'checkpoint';   // answered from the game's checkpoint
      if (item && item.game && inCp) show(item, pick, res ? res.ok : pick === item.answer);
    } catch (e) { /* the card must never break the game */ }
    return res;
  };
  const context = Q.context;
  if (typeof context === 'function') Q.context = function (c) {
    try { step = c && c.step; if (card && step !== 'checkpoint' && step !== 'brief' && !/^debrief/.test(step || '')) hide(); } catch (e) { /* ignore */ }
    return context.apply(this, arguments);
  };
})();

// "Predict first" card for the training missions (ENGS 23 class feedback, lessons G5 and G1). When a mission's brief
// comes up, a card beside the board asks one prediction about what the mission is about to show, with four choices.
// Any answer counts and none blocks the mission (SPACE or a click on the board still starts it). The answer is
// revealed with its reason as soon as it is picked, and when the mission is cleared the same card turns into a
// "Why it works" takeaway that ties the result to the equation behind it. Every number below was checked against the
// game's own DuelCore (see the PR that added it). Like the cards above, it only listens to QL.context and never
// touches the game's state or timing. Predictions are recorded through QL.answer as items 'predict-m1' … 'predict-m7'.
(function () {
  const Q = window.QL;
  if (!Q || typeof Q.context !== 'function' || typeof Q.answer !== 'function' || !Q.spec || typeof document === 'undefined') return;
  const wrap = document.getElementById('canvas-wrap'); if (!wrap) return;
  const P = [
    { objective: 'born',
      q: 'Sage starts at |0⟩. If you press MEASURE right now, what is your chance of winning?',
      choices: ['0%', '50%', '100%', 'It depends on where Sage is in the arena'], answer: 0,
      explain: 'P(1) = (1 − z)/2, and |0⟩ sits at the top of the sphere, z = +1, so P(1) = 0. The X-beam has to turn Sage first.',
      take: 'A full charge is a π pulse, and from |0⟩ P(1) = sin²(θ/2) = 1 at θ = π. Even with a ±11° aim error it is about 99%. MEASURE then gave |1⟩ with exactly the probability on the HUD. That is the Born rule, and a miss would have reset Sage to |0⟩.' },
    { objective: 'decohere',
      q: 'Sage starts at |1⟩, 100%. Outside the red hotspots T₁ = 90 s. What will Sage read after 20 s if it stays out of the hotspots?',
      choices: ['About 80%', 'About 0%', 'About 50%', 'Still 100% until it enters a hotspot'], answer: 0,
      explain: 'T₁ relaxation gives P(1) = e^(−t/T₁) = e^(−20/90) ≈ 0.80. The charge leaks away the whole time, but slowly out here.',
      take: 'P(1) fell as e^(−t/T₁). Out here T₁ = 90 s, so 20 s cost about 20%. Inside a hotspot T₁ = 4 s, and 4 s there leaves only e^(−1) ≈ 37%. An excited qubit is always running down, which is why real experiments measure in a time short compared with T₁.' },
    { objective: 'entangle',
      q: 'You are at |+⟩ and fire the coupler (E) at Sage, which is at |0⟩. Sage now reads 50%. If a MEASURE finds Sage in |1⟩, what does your own qubit hold?',
      choices: ['|1⟩ as well, the pair collapses together', '|0⟩, entangled qubits always come out opposite', 'Still 50%, your qubit was not measured', '|+⟩, where it was before'], answer: 0,
      explain: 'The CNOT turns |+⟩|0⟩ into (|00⟩ + |11⟩)/√2. Only |00⟩ and |11⟩ are left, so finding Sage in |1⟩ leaves you in |1⟩ too.',
      take: 'From |+⟩|0⟩ the CNOT made (|00⟩ + |11⟩)/√2. Each half alone reads 50%, yet the two results always match, so one MEASURE settled both. Pulsing your half cannot change Sage’s 50% (no signalling), it only swaps MATCH and OPPOSITE.' },
    { objective: 'rotate',
      q: 'You self-pulse from |0⟩ with a half charge (θ = π/2). What will your own P(1) read?',
      choices: ['50%', '25%', '71%', '100%'], answer: 0,
      explain: 'P(1) = sin²(θ/2) = sin²(π/4) = 0.5. 71% is sin(π/4), the amplitude, and the probability is its square.',
      take: 'A half charge put your qubit on the equator, P(1) = sin²(π/4) = 50%. That is a definite state with a direction on the sphere, not a coin that already landed. A second π/2 about the same axis takes it to |1⟩ every time. The armour that needed it is a game rule.' },
    { objective: 'eigen',
      q: 'Sage camps at |+⟩, where your X-beam does nothing. A T-phase turns it by π/4 about z. What is Sage’s P(1) right after the T lands?',
      choices: ['Still 50%', '100%', '0%', '85%'], answer: 0,
      explain: 'A turn about z never changes z, and P(1) = (1 − z)/2 depends only on z. T moves Sage 45° around the equator, off the x axis, so the X-beam works again.',
      take: 'T left P(1) at 50% but moved Sage 45° off the x axis, far outside the 10° zone where an X turn does nothing. A Z flip (π about z) would only send |+⟩ to |−⟩, still on the x axis. Clifford gates map axes to axes and T does not, which is why T gates are the scarce resource in a quantum computer.' },
    { objective: 'zeno',
      q: 'Sage is driven from |0⟩ and climbs as sin²(Ωt/2), reaching 100% after 6 s. What does it read 1.5 s after a reset?',
      choices: ['About 15%', '25%, a quarter of the way up', 'About 50%', 'About 4%'], answer: 0,
      explain: 'Here Ω = π/6 per second, so Ωt/2 = π/8 at 1.5 s and sin²(π/8) ≈ 0.15. The climb starts slowly, like (Ωt/2)², not in a straight line.',
      take: 'The climb starts as (Ωt/2)², so 1.5 s after each reset Sage reads only 15%, not the 25% a straight line would give. Check N times in a fixed time and the chance of ever finding |1⟩ falls about as 1/N. That is the Zeno effect, and the 2.5 s freeze is the game’s stand in for checking nonstop.' },
    { objective: 'rotate',
      q: 'At 15% fidelity your aim is about ±20°. A full π pulse at Sage, at |0⟩, lands 20° short. What does Sage read?',
      choices: ['About 97%', 'About 80%', 'About 89%', 'About 50%'], answer: 0,
      explain: 'P(1) = sin²(θ/2) = sin²(80°) ≈ 0.97. Near θ = π the curve is flat, so a small error costs little there.',
      take: 'A π pulse from |0⟩ forgives a small error, cos²(δ/2) ≈ 97% at δ = 20°. A π/2 pulse does not, it lands anywhere from 33% to 67%. At 90% fidelity the error is about ±2°. θ = Ωt only gives the angle you asked for if Ω is known, so real qubits are calibrated before every experiment.' },
  ];
  const id = i => 'predict-m' + (i + 1);
  const css = document.createElement('style');
  css.textContent = '.ql-pred{position:absolute;z-index:5;box-sizing:border-box;font:14px/1.45 Helvetica,Arial,sans-serif;color:#e8ecff;'
    + 'background:rgba(8,10,24,.95);border:1px solid #2fe0d0;border-radius:8px;padding:10px 32px 10px 14px;box-shadow:0 6px 24px rgba(0,0,0,.5)}'
    + '.ql-pred.side{right:calc(100% + 14px);top:18%}.ql-pred.below{left:0;right:0;top:calc(100% + 8px)}'
    + '.ql-pred h4{margin:0 0 4px;font:700 12px Helvetica,Arial,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:#2fe0d0}'
    + '.ql-pred p{margin:4px 0 0}.ql-pred .ch{display:flex;flex-direction:column;gap:5px;margin-top:8px}'
    + '.ql-pred .ch button{text-align:left;font:13.5px Helvetica,Arial,sans-serif;color:#e8ecff;background:#141a38;border:1px solid #4a56a0;border-radius:6px;padding:6px 9px;cursor:pointer}'
    + '.ql-pred .ch button:hover:not(:disabled){border-color:#2fe0d0}.ql-pred .ch button:disabled{cursor:default;opacity:.65}'
    + '.ql-pred .ch button.right{border-color:#3fe08a;opacity:1}.ql-pred .ch button.picked:not(.right){border-color:#ff5a72;opacity:1}'
    + '.ql-pred b.ok{color:#3fe08a}.ql-pred b.no{color:#ffb0bd}.ql-pred .note{color:#8f9ac4;font-size:12.5px}'
    + '.ql-pred .x{position:absolute;top:6px;right:6px;font:14px Helvetica,Arial,sans-serif;background:none;color:#aeb8e6;border:1px solid rgba(174,184,230,.4);border-radius:5px;padding:0 7px;cursor:pointer}';
  document.head.appendChild(css);
  let card = null, mi = -1, closed = false;
  const picks = {};
  const hide = () => { if (card) { card.remove(); card = null; } };
  function place() {
    if (!card) return;
    const r = wrap.getBoundingClientRect(), room = r.left - 28;   // room to the left of the board
    const side = room >= 230;
    card.className = 'ql-pred ' + (side ? 'side' : 'below');
    card.style.width = side ? Math.min(330, room) + 'px' : '';
  }
  addEventListener('resize', place);
  function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function shell(title) {
    hide();
    card = el('div', 'ql-pred'); card.setAttribute('role', 'region'); card.setAttribute('aria-label', title);
    card.appendChild(el('h4', null, title));
    const x = el('button', 'x', '✕'); x.type = 'button'; x.setAttribute('aria-label', 'Close');
    x.addEventListener('click', e => { e.stopPropagation(); closed = true; hide(); }); card.appendChild(x);
    wrap.appendChild(card); place();
    return card;
  }
  function verdict(i) {
    const it = P[i], k = picks[i];
    return (k === it.answer ? '<b class="ok">✓ Right.</b> ' : '<b class="no">Not quite.</b> The answer is "' + it.choices[it.answer] + '". ') + it.explain;
  }
  function showPredict(i) {
    const it = P[i], c = shell('Mission ' + (i + 1) + ' · predict first');
    c.appendChild(el('p', null, it.q));
    const ch = el('div', 'ch'), res = el('p', null, '');
    res.setAttribute('aria-live', 'polite');
    it.choices.forEach((t, k) => {
      const b = el('button', null, t); b.type = 'button';
      b.addEventListener('mousedown', e => e.stopPropagation());
      b.addEventListener('click', e => {
        e.stopPropagation(); if (picks[i] != null) return;
        picks[i] = k;
        try { Q.answer(id(i), k); } catch (err) { /* recording is optional */ }
        try { Q.event && Q.event('predict', { level: 'p:m' + (i + 1), ok: k === it.answer, value: k }); } catch (err) { /* optional */ }
        mark(); b.blur();
      });
      ch.appendChild(b);
    });
    function mark() {
      [...ch.children].forEach((b, k) => { b.disabled = picks[i] != null; b.classList.toggle('right', picks[i] != null && k === it.answer); b.classList.toggle('picked', picks[i] === k); });
      if (picks[i] != null) res.innerHTML = verdict(i) + ' <span class="note">Now play it and watch the readout.</span>';
    }
    c.appendChild(ch); c.appendChild(res);
    c.appendChild(el('p', 'note', 'Any answer is fine, and the mission starts with SPACE or a click on the board either way.'));
    mark();
  }
  function showTake(i) {
    const it = P[i], c = shell('Mission ' + (i + 1) + ' cleared · why it works');
    if (picks[i] != null) c.appendChild(el('p', 'note', 'You predicted "' + it.choices[picks[i]] + '"' + (picks[i] === it.answer ? ', which was right.' : '. The answer was "' + it.choices[it.answer] + '".')));
    c.appendChild(el('p', null, it.take));
  }
  const context = Q.context;
  Q.context = function (cx) {
    try {
      const m = /^mission (\d+)$/.exec((cx && cx.level) || ''), step = (cx && cx.step) || '';
      const i = m ? +m[1] - 1 : -1;
      if (i < 0 || !P[i]) { mi = -1; hide(); }
      else {
        if (i !== mi) { mi = i; closed = false; hide(); }
        if (step === 'brief') {
          closed = false;
          if (Q.addItems) Q.addItems([{ id: id(i), objective: P[i].objective, q: P[i].q, choices: P[i].choices, answer: P[i].answer, explain: P[i].explain }]);
          showPredict(i);
        } else if (step === 'debrief won') { if (!closed) showTake(i); }
        else if (step === 'debrief lost') { /* keep what is shown */ }
      }
    } catch (e) { /* the card must never break the game */ }
    return context.apply(this, arguments);
  };
})();
