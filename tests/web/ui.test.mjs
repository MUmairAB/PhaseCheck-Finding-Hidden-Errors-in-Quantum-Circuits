// Run the real page modules in the repository's small DOM, not in a browser.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { Element, Event, parseDocument } from './minimal_dom.mjs';
import { ExperimentState, configKey, finding } from '../../app/model.js';
import { circuitSvg, distributionRows, distributionSvg } from '../../app/charts.js';
import { mountWorkbench } from '../../app/ui.js';
import { MotionControl, sphereSvg } from '../../app/spheres.js';

// Set PYTHON when Qiskit is installed in another environment.
const python = process.env.PYTHON || 'python';
const fixture = JSON.parse(execFileSync(python, [fileURLToPath(new URL('./make_fixture.py', import.meta.url))], {
  env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
  encoding: 'utf8', timeout: 60000,
}));
const html = readFileSync(new URL('../../app/index.html', import.meta.url), 'utf8');
const copy = value => structuredClone(value);
const tick = () => new Promise(resolve => setImmediate(resolve));

// These small additions implement only DOM APIs the new page uses. No layout or
// browser networking is simulated, so passing these checks is not browser QA.
Element.prototype.closest = function(tag) {
  for (let node = this; node; node = node.parentNode) if (node.localName === tag) return node;
  return null;
};
Object.defineProperty(Element.prototype, 'dataset', { get() {
  return Object.fromEntries([...this.attributeMap].filter(([key]) => key.startsWith('data-')).map(([key,value]) => [key.slice(5).replace(/-([a-z])/g, (_,letter) => letter.toUpperCase()), value]));
}});
Object.defineProperty(Element.prototype, 'innerHTML', {
  get() { return this.htmlSource || ''; },
  set(value) {
    this.htmlSource = value;
    const fragment = parseDocument(value, this.ownerDocument.URL);
    const nodes = [...fragment.childNodes];
    const adopt = node => { node.ownerDocument = this.ownerDocument; node.childNodes.forEach(adopt); };
    nodes.forEach(adopt);
    this.replaceChildren(...nodes);
  },
});

function documentForPage() {
  const document = parseDocument(`<body>${html}</body>`, 'http://127.0.0.1:8769/');
  document.querySelectorAll = selector => {
    const tags = selector.split(',').map(part => part.trim().split(' ').at(-1));
    return [...document.descendants()].filter(element => tags.includes(element.localName));
  };
  return document;
}

function viewFor(config) {
  const key = ['bell','cluster3','cluster5'].includes(config.example) ? config.example : config.edit === 'delete@0' ? 'deleted' : config.settings === 'stabilizers' ? 'extended' : config.settings === 'XZZZ' ? 'custom' : 'fixed';
  return { ...copy(fixture[key]), config: copy(config) };
}

async function page(overrides = {}) {
  const document = documentForPage(), calls = { analyze: [], run: [], download: [] };
  const bridge = {
    info: async () => ({ label: 'local test fixture', seed: 20261007, can_repeat: true, eligible: true }),
    analyze: async config => { calls.analyze.push(copy(config)); return viewFor(config); },
    run: async config => { calls.run.push(copy(config)); return { ...copy(fixture.result), config: copy(config) }; },
    download: async id => { calls.download.push(id); },
    ...overrides,
  };
  const state = await mountWorkbench(bridge, document);
  return { document, state, calls, $: id => document.getElementById(id),
    button: predicate => [...document.descendants()].find(e => e.localName === 'button' && predicate(e.dataset)) };
}

function click(element) { element.click(); }
function change(element, value, kind = 'change') { element.value = value; element.dispatchEvent(new Event(kind, { bubbles: true })); }

test('exact map, circuits and distributions render without submitting', async () => {
  const p = await page();
  assert.equal(p.calls.run.length, 0);
  assert.match(p.$('coverage-summary').textContent, /10 \/ 17/);
  assert.match(p.$('finding').textContent, /Same ZZZZ outcomes/);
  assert.match(p.$('reference-circuit').innerHTML, /<svg/);
  assert.equal(p.$('run').disabled, false);
  assert.equal(p.$('download').hidden, true);
});

test('the reveal preset selects the new setting, not the previous chart', async () => {
  const p = await page(); click(p.$('stabilizer-preset')); await tick();
  assert.equal(p.state.config.settings, 'stabilizers');
  assert.equal(p.$('basis-heading').textContent, 'ZXZX');
  const index = p.state.view.coverage.settings.indexOf(p.$('basis-heading').textContent);
  assert.equal(p.state.view.selected_edit.visibility.visible_by_setting[index], true);
  assert.match(p.$('finding').textContent, /reveals this edit/);
  assert.equal(p.calls.run.length, 0);
});

test('map cell selection connects known edit, circuit and selected basis', async () => {
  const p = await page();
  click(p.$('workflow-next'));
  clickVisible(p.$('workflow-next'));
  clickVisible(p.$('open-coverage'));
  const cell = p.button(data => data.cellEdit === 'delete@0' && data.cellBasis === 'XXXX');
  cell.focus(); click(cell); await tick();
  assert.equal(p.state.config.edit, 'delete@0');
  assert.equal(p.$('edit').value, 'delete@0');
  assert.equal(p.$('basis-heading').textContent, 'XXXX');
  assert.match(p.$('candidate-circuit').textContent, /deleted/);
  assert.equal(p.calls.run.length, 0);
  assert.equal(p.document.activeElement.dataset.cellEdit, 'delete@0');
  assert.equal(p.document.activeElement.dataset.cellBasis, 'XXXX');
});

test('keyboard focus remains on a setting after the chart changes', async () => {
  const p = await page();
  click(p.$('workflow-next'));
  clickVisible(p.$('workflow-next'));
  const button = p.button(data => data.basis === 'XXXX' && data.basisSource === 'list');
  button.focus(); click(button);
  assert.equal(p.document.activeElement.dataset.basis, 'XXXX');
  assert.equal(p.$('basis-heading').textContent, 'XXXX');
});

test('single-qubit axis controls build a new measurement setting', async () => {
  const p = await page();
  click(p.button(data => data.axis === '0:X'));
  click(p.$('add-basis')); await tick();
  assert.equal(p.state.config.settings, 'XZZZ');
  assert.equal(p.$('basis-heading').textContent, 'XZZZ');
  assert.equal(p.calls.run.length, 0);
});

test('delayed run locks controls and cannot submit twice', async () => {
  let resolve, submissions = 0;
  const p = await page({ run: config => { submissions++; return new Promise(done => { resolve = () => done({ ...copy(fixture.result), config }); }); } });
  click(p.$('run'));
  for (const id of ['run', 'shots', 'edit', 'example']) assert.equal(p.$(id).disabled, true, id);
  click(p.$('run')); assert.equal(submissions, 1);
  assert.equal(p.$('download').hidden, true);
  resolve(); await tick();
  assert.equal(p.$('run').disabled, false);
  assert.equal(p.$('download').hidden, false);
});

test('editing controls clears result, observed symbols and matching download', async () => {
  const p = await page(); click(p.$('run')); await tick();
  assert.equal(p.$('download').hidden, false);
  assert.equal(p.$('observed-legend').hidden, false);
  change(p.$('shots'), '2048', 'input');
  assert.equal(p.state.result, null);
  assert.equal(p.$('download').hidden, true);
  assert.equal(p.$('observed-legend').hidden, true);
  assert.equal(p.$('run').disabled, true);
  assert.equal(p.$('shots').disabled, false);
  change(p.$('shots'), '2048'); await tick();
  assert.equal(p.$('run').disabled, false);
});

test('invalid shot input can be corrected without a page reload', async () => {
  const p = await page({ analyze: async config => { if (config.shots <= 0) throw new Error('positive shots required'); return viewFor(config); } });
  change(p.$('shots'), '', 'input'); change(p.$('shots'), ''); await tick();
  assert.equal(p.$('run').disabled, true); assert.equal(p.$('shots').disabled, false);
  change(p.$('shots'), '512', 'input'); change(p.$('shots'), '512'); await tick();
  assert.equal(p.$('run').disabled, false); assert.equal(p.state.config.shots, 512);
});

test('failed retry removes old result and cannot say pass', async () => {
  let attempts = 0;
  const p = await page({ run: async config => { if (++attempts === 2) throw new Error('fixture failure'); return { ...copy(fixture.result), config }; } });
  click(p.$('run')); await tick(); click(p.$('run')); await tick();
  assert.equal(p.$('download').hidden, true);
  assert.equal(p.state.result, null);
  assert.equal(p.$('result-tag').textContent, 'NOT COMPLETED');
  assert.match(p.$('result-content').textContent, /fixture failure/);
});

test('mismatched response cannot become a displayed result', async () => {
  const p = await page({ run: async config => ({ ...copy(fixture.result), config: { ...config, shots: 1 } }) });
  click(p.$('run')); await tick();
  assert.equal(p.state.result, null); assert.equal(p.$('download').hidden, true);
  assert.match(p.$('app-status').textContent, /does not match/);
});

test('a programmatic edit during a pending run also invalidates its response', async () => {
  let release;
  const p = await page({ run: config => new Promise(resolve => { release = () => resolve({ ...copy(fixture.result), config }); }) });
  click(p.$('run'));
  change(p.$('shots'), '2048', 'input');
  release(); await tick();
  assert.equal(p.state.result, null); assert.equal(p.$('download').hidden, true);
});

test('download receives only the currently displayed run ID', async () => {
  const p = await page(); click(p.$('run')); await tick(); click(p.$('download')); await tick();
  assert.deepEqual(p.calls.download, [p.state.result.run_id]);
  click(p.$('fixed-preset')); await tick(); click(p.$('download')); await tick();
  assert.equal(p.calls.download.length, 1);
});

test('unverified route remains descriptive and one-attempt only', async () => {
  const p = await page({ info: async () => ({ can_repeat: false, eligible: false, label: 'unverified', seed: 1 }), run: async config => ({ ...copy(fixture.result), config, status: 'descriptive', reason: 'counts semantics unverified', verdicts: null, descriptive: [] }) });
  click(p.$('run')); await tick();
  assert.equal(p.$('result-tag').textContent, 'DESCRIPTIVE ONLY');
  assert.doesNotMatch(p.$('result-content').textContent, /Discrepancy detected|No discrepancy detected/);
  assert.equal(p.$('run').disabled, true);
});

test('failed initial bridge leaves no usable Run', async () => {
  const p = await page({ info: async () => { throw new Error('bridge absent'); } });
  assert.equal(p.$('run').disabled, true); assert.equal(p.$('download').hidden, true);
  assert.match(p.$('app-status').textContent, /bridge absent/);
});

test('out-of-order analyses cannot overwrite current controls', () => {
  const state = new ExperimentState();
  const first = state.capture(); state.change({ shots: 2048 }); const second = state.capture();
  assert.equal(state.acceptView(first, viewFor(first.config)), false);
  assert.equal(state.acceptView(second, viewFor(second.config)), true);
  assert.equal(configKey(state.view.config), configKey(state.config));
});

test('chart frequencies use actual totals and missing counts remain missing', () => {
  const distribution = fixture.bell.distributions[0];
  const rows = distributionRows(distribution, { counts: [{ role: 'reference', basis: distribution.basis, counts: { '00': 3, '11': 1 } }] });
  assert.equal(rows[0].referenceFrequency, .75);
  assert.equal(rows[0].candidateFrequency, null);
  assert.equal(rows[0].candidateCount, null);
  assert.match(distributionSvg(rows, distribution.basis), /PROBABILITY \/ FREQUENCY/);
});

test('equivalent preparations are not mislabeled as blind faults', () => {
  const view = copy(fixture.fixed); view.selected_edit.visibility.input_equivalent = true;
  assert.equal(finding(view, 'ZZZZ').title, 'Same prepared state');
});

test('deleted gate marks its actual wires and the circuit exposes text', () => {
  const diagram = circuitSvg(fixture.deleted.circuits.candidate, 'Candidate');
  assert.match(diagram, /removed q0/); assert.match(diagram, /deleted/);
  assert.match(diagram, /role="img"/);
});

function visible(element) {
  for (let node = element; node; node = node.parentNode) if (node.hidden) return false;
  return true;
}
function clickVisible(element) {
  assert.equal(visible(element), true, 'The control must be in the displayed stage');
  assert.equal(element.disabled, false, 'The control must be available');
  click(element);
}
function visibleStages(p) {
  return [0,1,2,3,4].filter(index => !p.$(`stage-${index}`).hidden);
}
function advanceToRun(p) {
  while (p.state.workflow.stage < 4) clickVisible(p.$('workflow-next'));
  assert.deepEqual(visibleStages(p), [4]);
}
function advanceToReveal(p) {
  while (p.state.workflow.stage < 3) clickVisible(p.$('workflow-next'));
}

test('guided entry exposes one decision and keeps future stages out of the page', async () => {
  const p = await page();
  assert.deepEqual(visibleStages(p), [0]);
  assert.equal(visible(p.$('example')), true);
  assert.equal(visible(p.$('basis-list')), false);
  assert.equal(visible(p.$('run')), false);
  assert.equal(p.button(data => data.step === '3').disabled, true);
  assert.equal(p.calls.run.length, 0);
  p.state.workflow.go(3);
  assert.deepEqual(visibleStages(p), [0]);
});

test('Next and Back retain selections, the live basis and unsaved axis choices', async () => {
  const p = await page(); advanceToReveal(p);
  assert.deepEqual(visibleStages(p), [3]);
  assert.equal(p.$('step-status-0').textContent, 'Visited');
  clickVisible(p.$('stabilizer-preset')); await tick();
  clickVisible(p.button(data => data.axis === '0:X'));
  const settings = configKey(p.state.config);
  clickVisible(p.$('workflow-next'));
  assert.deepEqual(visibleStages(p), [4]);
  assert.match(p.$('budget').textContent, /15,360/);
  assert.match(p.$('run-review').textContent, /XZXZ.*ZXZX/);
  clickVisible(p.$('workflow-back'));
  assert.equal(configKey(p.state.config), settings);
  assert.equal(p.$('basis-heading').textContent, 'ZXZX');
  assert.equal(p.button(data => data.axis === '0:X').getAttribute('aria-pressed'), 'true');
  assert.match(p.$('axis-draft').textContent, /draft axes/);
  clickVisible(p.$('workflow-back'));
  assert.equal(configKey(p.state.config), settings);
  assert.equal(p.calls.run.length, 0);
});

test('stage navigation moves focus to the instruction and marks one current step', async () => {
  const p = await page(); clickVisible(p.$('workflow-next'));
  assert.equal(p.document.activeElement.id, 'journey-heading');
  assert.match(p.$('step-counter').textContent, /STEP 2 OF 5/);
  const current = [...p.document.descendants()].filter(e => e.getAttribute('aria-current') === 'step');
  assert.equal(current.length, 1); assert.equal(current[0].dataset.step, '1');
});

test('only Run submits; a delayed run focuses its result when it returns', async () => {
  let release, calls = 0;
  const p = await page({ run: config => { calls++; return new Promise(resolve => { release = () => resolve({ ...copy(fixture.result), config }); }); } });
  advanceToRun(p); assert.equal(calls, 0);
  clickVisible(p.$('run'));
  assert.deepEqual(visibleStages(p), [4]);
  assert.equal(p.$('workflow-back').disabled, true);
  assert.equal(p.$('workflow-next').disabled, true);
  p.state.workflow.go(0); assert.deepEqual(visibleStages(p), [4]);
  release(); await tick();
  assert.deepEqual(visibleStages(p), [4]); assert.equal(calls, 1);
  assert.equal(p.$('distribution-panel').parentNode.id, 'result-preview');
  assert.equal(visible(p.$('download')), true);
  assert.equal(p.document.activeElement.id, 'result-heading');
});

test('revisiting stages preserves the same result and matching download', async () => {
  const p = await page(); advanceToRun(p); clickVisible(p.$('run')); await tick();
  const id = p.state.result.run_id;
  clickVisible(p.$('workflow-next')); assert.deepEqual(visibleStages(p), [3]);
  assert.equal(p.$('distribution-panel').parentNode.id, 'measurement-preview');
  assert.equal(p.state.result.run_id, id);
  clickVisible(p.button(data => data.step === '4'));
  clickVisible(p.$('download')); await tick();
  assert.deepEqual(p.calls.download, [id]); assert.equal(p.calls.run.length, 1);
});

test('editing a visited stage clears sampled evidence but preserves navigation', async () => {
  const p = await page(); advanceToRun(p); clickVisible(p.$('run')); await tick();
  clickVisible(p.$('workflow-next'));
  clickVisible(p.$('stabilizer-preset')); await tick();
  assert.equal(p.state.result, null); assert.equal(p.state.workflow.furthest, 4);
  assert.equal(p.$('step-status-4').textContent, 'Needs a run');
  clickVisible(p.button(data => data.step === '4'));
  assert.equal(p.$('download').hidden, true);
  assert.match(p.$('result-content').textContent, /Controls changed/);
  assert.equal(p.calls.run.length, 1);
});

test('a failed attempt shows its failure and permits local recovery on Check', async () => {
  const p = await page({ run: async () => { throw new Error('backend fixture failure'); } });
  advanceToRun(p); clickVisible(p.$('run')); await tick();
  assert.deepEqual(visibleStages(p), [4]);
  assert.equal(p.$('result-tag').textContent, 'NOT COMPLETED');
  assert.equal(p.$('download').hidden, true);
  assert.equal(p.$('run').disabled, false);
  assert.match(p.$('result-content').textContent, /backend fixture failure/);
  assert.equal(p.document.activeElement.id, 'result-heading');
});

test('result setting inspection retains the run and its keyboard focus', async () => {
  const p = await page(); advanceToRun(p); clickVisible(p.$('run')); await tick();
  const button = p.button(data => data.basisSource === 'list' && data.basis === 'XXXX');
  button.focus(); clickVisible(button);
  assert.equal(p.$('basis-heading').textContent, 'XXXX');
  assert.equal(p.document.activeElement.dataset.basisSource, 'list');
  assert.equal(p.document.activeElement.dataset.basis, 'XXXX');
  assert.equal(p.calls.run.length, 1); assert.ok(p.state.result);
});

test('a blocked load cannot advance the wizard', async () => {
  const p = await page({ info: async () => { throw new Error('unavailable'); } });
  assert.equal(p.$('workflow-next').disabled, true);
  p.state.workflow.next(); p.state.workflow.go(1);
  assert.deepEqual(visibleStages(p), [0]);
  assert.equal(p.calls.run.length, 0);
});

test('all preserved controls have unique IDs after restructuring', async () => {
  const p = await page();
  const ids = [...p.document.descendants()].map(e => e.id).filter(Boolean);
  assert.equal(ids.length, new Set(ids).size);
  for (const id of ['example','edit','shots','run','basis-list','axis-controls','add-basis','coverage-table','reference-circuit','candidate-circuit','distribution-chart','result-content','download']) assert.ok(p.$(id), id);
});


test('state and edit stages expose separate decisions', async () => {
  const p = await page();
  assert.equal(visible(p.$('example')), true);
  assert.equal(visible(p.$('edit')), false);
  assert.equal(visible(p.$('reference-circuit')), true);
  assert.equal(visible(p.$('candidate-circuit')), false);
  clickVisible(p.$('workflow-next'));
  assert.equal(visible(p.$('example')), false);
  assert.equal(visible(p.$('edit')), true);
  assert.equal(visible(p.$('reference-circuit')), true);
  assert.equal(visible(p.$('candidate-circuit')), true);
});

test('reveal preset synchronizes chart, four spheres and accessible axis buttons', async () => {
  const p = await page(); advanceToReveal(p);
  clickVisible(p.$('stabilizer-preset')); await tick();
  const settings = ['Z','X','Z','X'];
  for (let q=0;q<4;q++) {
    assert.equal(p.button(data => data.axis === `${q}:${settings[q]}`).getAttribute('aria-pressed'), 'true');
  }
  assert.match(p.$('axis-draft').textContent, /ZXZX.*selected setting/);
  assert.match(p.$('selected-coverage').textContent, /ZXZX.*1.00/);
  assert.equal(p.calls.run.length, 0);
});

test('draft axis changes are visible but never replace the chart until added', async () => {
  const p = await page(); advanceToReveal(p);
  const before = configKey(p.state.config), analyses = p.calls.analyze.length;
  const axis = p.button(data => data.axis === '0:X'); axis.focus(); clickVisible(axis);
  assert.equal(configKey(p.state.config), before);
  assert.equal(p.calls.analyze.length, analyses);
  assert.equal(p.$('basis-heading').textContent, 'ZZZZ');
  assert.match(p.$('axis-draft').textContent, /XZZZ.*draft/);
  assert.equal(p.document.activeElement.dataset.axis, '0:X');
  clickVisible(p.$('add-basis')); await tick();
  assert.equal(p.$('basis-heading').textContent, 'XZZZ');
  assert.equal(p.state.config.settings, 'XZZZ');
  assert.equal(p.calls.run.length, 0);
});

test('adding a setting already present only selects its preview and keeps a result', async () => {
  const p = await page(); advanceToRun(p); clickVisible(p.$('run')); await tick();
  const id = p.state.result.run_id;
  clickVisible(p.$('workflow-back'));
  const before = p.calls.analyze.length;
  clickVisible(p.$('add-basis')); await tick();
  assert.equal(p.calls.analyze.length, before);
  assert.equal(p.state.result.run_id, id);
  assert.match(p.$('app-status').textContent, /already in your schedule/);
});

test('full map opens explicitly and close returns keyboard focus', async () => {
  const p = await page(); advanceToReveal(p);
  assert.equal(p.$('coverage-panel').hidden, true);
  clickVisible(p.$('open-coverage'));
  assert.equal(p.$('coverage-panel').hidden, false);
  assert.equal(p.$('open-coverage').getAttribute('aria-expanded'), 'true');
  assert.equal(p.document.activeElement.id, 'coverage-heading');
  clickVisible(p.$('close-coverage'));
  assert.equal(p.$('coverage-panel').hidden, true);
  assert.equal(p.document.activeElement.id, 'open-coverage');
  assert.equal(p.calls.run.length, 0);
});

test('motion pause survives stage navigation and scientific rerenders', async () => {
  const p = await page(); advanceToReveal(p);
  clickVisible(p.$('motion-toggle'));
  assert.equal(p.$('phasecheck').getAttribute('data-motion'), 'paused');
  assert.equal(p.$('motion-toggle').getAttribute('aria-pressed'), 'true');
  clickVisible(p.$('stabilizer-preset')); await tick();
  clickVisible(p.$('workflow-next')); clickVisible(p.$('workflow-back'));
  assert.equal(p.$('phasecheck').getAttribute('data-motion'), 'paused');
  clickVisible(p.$('motion-toggle'));
  assert.equal(p.$('phasecheck').getAttribute('data-motion'), 'playing');
  assert.equal(p.calls.run.length, 0);
});

test('system reduced motion overrides motion playback, including a preference change', () => {
  const d = documentForPage(); let notify;
  const media = { matches:true, addEventListener: (event, callback) => { notify=callback; } };
  const motion = new MotionControl(d.getElementById('phasecheck'), d.getElementById('motion-toggle'), media);
  assert.equal(motion.root.getAttribute('data-motion'), 'paused');
  assert.equal(motion.button.disabled, true);
  media.matches=false; notify();
  assert.equal(motion.button.disabled, false);
  assert.equal(motion.root.getAttribute('data-motion'), 'playing');
  click(motion.button); media.matches=true; notify(); media.matches=false; notify();
  assert.equal(motion.root.getAttribute('data-motion'), 'paused');
});

test('sphere drawings cannot claim a measured energy or pure qubit state', () => {
  const drawing = sphereSvg(1, 'X', true);
  assert.match(drawing, /aria-hidden="true"/);
  assert.match(drawing, /data-sphere-axis="X"/);
  assert.doesNotMatch(drawing, /energy|state vector|keV|eV|joule|<text/i);
});


test('backtracking keeps sampled symbols off exact previews and restores them on Check', async () => {
  const p = await page(); advanceToRun(p); clickVisible(p.$('run')); await tick();
  const id = p.state.result.run_id;
  assert.equal(p.$('observed-legend').hidden, false);
  clickVisible(p.$('workflow-back'));
  assert.equal(p.$('observed-legend').hidden, true);
  assert.equal(p.state.result.run_id, id);
  clickVisible(p.$('workflow-next'));
  assert.equal(p.$('observed-legend').hidden, false);
  assert.equal(p.state.result.run_id, id);
});

test('sphere rim highlights only the known inserted Z qubit', async () => {
  const p = await page(); advanceToReveal(p);
  const spheres = [...p.document.descendants()].filter(e => e.getAttribute('data-known-edit') !== null);
  assert.equal(spheres.length, 4);
  assert.deepEqual(spheres.map(s => s.getAttribute('data-known-edit')), ['false','true','false','false']);
});

test('all circuit widths create the matching number of axis controls without duplicate SVG IDs', async () => {
  for (const [example, width] of [['bell',2],['cluster3',3],['cluster4',4],['cluster5',5]]) {
    const p = await page();
    change(p.$('example'), example); await tick();
    advanceToReveal(p);
    const axes = [...p.document.descendants()].filter(e => e.dataset?.axis);
    assert.equal(axes.length, width * 3, example);
    assert.equal(axes.filter(e => e.getAttribute('aria-pressed') === 'true').length, width);
    assert.match(p.$('axis-draft').textContent, new RegExp('^'+'Z'.repeat(width)));
    const ids = [...p.document.descendants()].map(e => e.id).filter(Boolean);
    assert.equal(ids.length, new Set(ids).size);
    assert.equal(p.calls.run.length, 0);
  }
});


test('axis choices preserve sphere nodes so the ring can animate without resetting particles', async () => {
  const p = await page(); advanceToReveal(p);
  const sphere = p.$('axis-sphere-0');
  clickVisible(p.button(data => data.axis === '0:X'));
  assert.equal(p.$('axis-sphere-0'), sphere);
  assert.equal(sphere.getAttribute('data-sphere-axis'), 'X');
  assert.equal(p.$('axis-label-0').textContent, 'q0 → X');
});
