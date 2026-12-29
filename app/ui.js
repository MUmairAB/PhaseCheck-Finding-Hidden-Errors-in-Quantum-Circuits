import { ExperimentState, cellState, escapeHtml as esc, extraSettings, finding } from './model.js';
import { circuitSvg, distributionRows, distributionSvg, valuesTable } from './charts.js';
import { GuidedWorkflow } from './guided.js';
import { sphereSvg, MotionControl } from './spheres.js';

export async function mountWorkbench(bridge, documentRoot = document) {
  const state = new ExperimentState();
  const byId = id => documentRoot.getElementById(id);
  const all = selector => [...documentRoot.querySelectorAll(selector)];
  const workflow = new GuidedWorkflow(documentRoot);
  const motion = new MotionControl(byId('phasecheck'), byId('motion-toggle'));
  workflow.onStageChange = () => renderDistribution();
  state.workflow = workflow;
  state.motion = motion;
  let basis = 'ZZZZ';
  let axes = [];
  let axesEdited = false;
  let axesRenderKey = null;
  let focusHint = null;
  function rememberFocus() {
    const active = documentRoot.activeElement;
    if (active?.localName === 'button' && Object.keys(active.dataset).length) {
      focusHint = { ...active.dataset };
    }
  }
  function restoreFocus() {
    if (!focusHint) return;
    const target = all('button').find(button => Object.entries(focusHint).every(([key, value]) => button.dataset[key] === value));
    if (target && !target.disabled) target.focus();
    focusHint = null;
  }
  const status = (message, error = false) => {
    byId('app-status').textContent = message;
    byId('app-status').className = `pc-status${error ? ' pc-error' : ''}`;
  };

  function lockControls() {
    const locked = state.busy || state.loading || !state.route;
    all('#phasecheck button, #phasecheck select, #phasecheck input').forEach(control => {
      if (control.id !== 'download') control.disabled = locked || (!state.view && !['example', 'edit', 'shots'].includes(control.id));
    });
    byId('run').disabled = !state.canRun();
    byId('download').disabled = state.busy || !state.result;
    byId('run').textContent = state.busy ? 'Running one batch…' : 'Run sampled check →';
    if (!state.busy && state.attempted && !state.route?.can_repeat) {
      byId('run').textContent = 'Stop and Run to submit again';
    }
    byId('workbench').setAttribute('aria-busy', String(state.busy || state.loading));
    if (state.view && !locked) {
      byId('stabilizer-preset').disabled = state.view.stabilizers.length === 0;
      byId('add-basis').disabled = state.view.extra.length >= 6;
    }
    workflow.update(state);
    motion.render();
  }

  function renderDistribution(view = state.view) {
    if (!view) return;
    const distribution = view.distributions.find(d => d.basis === basis) || view.distributions[0];
    basis = distribution.basis;
    const rows = distributionRows(distribution, workflow.stage === 4 ? state.result : null);
    const info = finding(view, basis);
    byId('finding').className = `pc-finding ${info.tone}`;
    byId('finding').innerHTML = `<h3>${esc(info.title)}</h3><p>${esc(info.text)}</p>`;
    byId('basis-heading').textContent = basis;
    byId('distribution-caption').textContent = `Exact ideal predictions in ${basis}. ${info.tone === 'pc-warning' ? 'The two distributions coincide.' : info.tone ? 'The two distributions differ.' : 'The prepared states are equivalent.'}`;
    byId('distribution-chart').innerHTML = distributionSvg(rows, basis);
    byId('distribution-table').innerHTML = valuesTable(rows);
    byId('observed-legend').hidden = !rows.some(row => row.referenceFrequency !== null || row.candidateFrequency !== null);
  }

  function renderBasisList() {
    if (!state.view) return;
    byId('basis-list').innerHTML = state.view.coverage.settings.map((setting, index) => `<span class="pc-basis-group"><button type="button" data-basis="${setting}" data-basis-source="list" class="${index >= 4 ? 'pc-extra' : ''}" aria-pressed="${setting === basis}" aria-label="Inspect ${setting}${index < 4 ? ', fixed setting' : ', added setting'}">${setting}</button>${index >= 4 ? `<button type="button" class="pc-remove" data-remove="${setting}" aria-label="Remove ${setting}">×</button>` : ''}</span>`).join('');
  }

  function renderAxes() {
    if (axes.length !== state.view.num_qubits) { axes = basis.split(''); axesEdited = false; }
    const edit = state.view.circuits.candidate.edit;
    const edited = edit?.kind === 'insert_z' ? [edit.qubit] : edit?.qubits || [];
    const key = `${state.view.num_qubits}:${state.view.selected_edit.id}`;
    if (key !== axesRenderKey) {
      byId('axis-controls').innerHTML = axes.map((axis, q) => `<div class="pc-axis-control">${sphereSvg(q, axis, edited.includes(q))}<span id="axis-label-${q}" class="pc-axis-label">q${q} → ${axis}</span><div class="pc-axis-group" role="group" aria-label="Measurement axis for qubit ${q}">${['X','Y','Z'].map(letter => `<button type="button" data-axis="${q}:${letter}" aria-pressed="${axis === letter}" aria-label="Measure qubit ${q} in ${letter}">${letter}</button>`).join('')}</div></div>`).join('');
      axesRenderKey = key;
    }
    // Keep the same SVG nodes so axis-ring transitions and particle motion
    // continue across choices instead of restarting on every button press.
    for (const control of all('button').filter(button => button.dataset.axis)) {
      const [q, letter] = control.dataset.axis.split(':');
      control.setAttribute('aria-pressed', String(axes[Number(q)] === letter));
    }
    axes.forEach((axis, q) => {
      byId(`axis-sphere-${q}`).setAttribute('data-sphere-axis', axis);
      byId(`axis-label-${q}`).textContent = `q${q} → ${axis}`;
    });
    byId('axis-draft').textContent = `${axes.join('')} · ${axesEdited ? 'draft axes; add to update the chart' : 'selected setting · q0 first'}`;
  }

  function renderCoverage() {
    const view = state.view, matrix = view.coverage;
    const changed = matrix.num_edits - matrix.num_input_equivalent;
    byId('coverage-summary').innerHTML = `<div class="pc-metric pc-metric-amber"><b>${matrix.fixed.count} / ${changed}</b><span>Blind with fixed four</span></div><div class="pc-metric"><b>${matrix.extended.count} / ${changed}</b><span>Blind with your schedule</span></div>`;
    byId('coverage-edit').textContent = `Selected edit: ${view.selected_edit.description}`;
    byId('coverage-scope').textContent = `${matrix.num_edits} enumerated edits · ${matrix.num_input_equivalent} equivalent`;
    byId('selected-coverage').innerHTML = `<table class="pc-selected-table"><thead><tr><th>Setting</th><th>Exact difference</th></tr></thead><tbody>${view.distributions.map(distribution => {
      const difference = Object.keys(distribution.reference).reduce((sum, outcome) => sum + Math.abs(distribution.reference[outcome] - distribution.candidate[outcome]), 0) / 2;
      const index = matrix.settings.indexOf(distribution.basis), visible = view.selected_edit.visibility.visible_by_setting[index];
      const value = difference < 1e-12 ? '0.00' : difference < .005 ? difference.toExponential(2) : difference.toFixed(2);
      return `<tr class="${distribution.basis === basis ? 'pc-selected-setting' : ''}"><th scope="row"><button type="button" data-basis="${distribution.basis}" data-basis-source="coverage" aria-pressed="${distribution.basis === basis}">${distribution.basis}</button></th><td><span class="pc-visibility ${visible ? 'pc-lit' : ''}" aria-label="${visible ? 'Visible' : 'Blind'}">${visible ? '●' : '○'}</span> ${value}</td></tr>`;
    }).join('')}</tbody></table>`;
    const selected = view.selected_edit.visibility;
    byId('measurement-hint').textContent = selected.input_equivalent ? 'The prepared state is unchanged.' : selected.visible_to_extended ? 'Your schedule contains a setting that sees this edit.' : view.stabilizers.length ? 'Your schedule is blind to this edit. Try adding the stabilizer settings.' : 'Inspect the fixed settings to find which ones see the edit.';
    const labels = { visible: 'Visible', blind: 'Blind', equivalent: 'Same prepared state' };
    const symbols = { visible: '●', blind: '○', equivalent: '—' };
    byId('coverage-table').innerHTML = `<table class="pc-coverage-table"><caption>${matrix.num_edits} enumerated single-gate edits · ${matrix.num_input_equivalent} leave the prepared state unchanged</caption><thead><tr><th scope="col">KNOWN EDIT</th>${matrix.settings.map((setting, i) => `<th scope="col" class="${i === 4 ? 'pc-extra-column' : ''}"><button type="button" data-basis="${setting}" aria-label="Inspect ${setting}">${setting}</button></th>`).join('')}</tr></thead><tbody>${matrix.rows.map(row => `<tr class="${row.mutant_id === view.selected_edit.id ? 'pc-active-row' : ''}"><th scope="row"><button type="button" data-edit="${esc(row.mutant_id)}" title="${esc(view.edits.find(edit => edit.id === row.mutant_id).description)}">${esc(row.mutant_id)}</button></th>${matrix.settings.map((setting, i) => {
      const kind = cellState(row, i);
      return `<td class="${i === 4 ? 'pc-extra-column' : ''}"><button type="button" data-cell-edit="${esc(row.mutant_id)}" data-cell-basis="${setting}" class="pc-${kind}" aria-pressed="${row.mutant_id === view.selected_edit.id && setting === basis}" aria-label="${esc(row.mutant_id)}, ${setting}: ${labels[kind]}">${symbols[kind]}</button></td>`;
    }).join('')}</tr>`).join('')}</tbody></table>`;
  }

  function renderView() {
    const view = state.view;
    byId('example').value = state.config.example;
    byId('edit').innerHTML = view.edits.map(edit => `<option value="${esc(edit.id)}">${esc(edit.id)}</option>`).join('');
    byId('edit').value = view.selected_edit.id;
    byId('edit-description').textContent = view.selected_edit.description;
    byId('shots').value = state.config.shots;
    byId('reference-circuit').innerHTML = circuitSvg(view.circuits.reference, 'Reference');
    byId('candidate-circuit').innerHTML = circuitSvg(view.circuits.candidate, 'Candidate');
    const budget = view.budget;
    byId('budget').textContent = `${budget.circuits} circuits × ${budget.shots_per_circuit.toLocaleString()} shots = ${budget.total_shots.toLocaleString()} total shots. Includes 3 mapping probes. One batch submission.`;
    renderDistribution(); renderBasisList(); renderAxes(); renderCoverage(); lockControls(); restoreFocus();
  }

  function verdictCard(name, pair) {
    const candidate = pair.candidate, reference = pair.reference;
    const title = candidate.detected ? 'Discrepancy detected' : 'No discrepancy detected';
    const meaning = { 'blind spot': 'Blind spot: these settings cannot see this known edit.', 'missed at this budget': 'The exact change was missed at this shot budget.', 'alpha-level alarm': 'Alarm despite equal ideal distributions: a statistical false alarm.', 'as expected': 'This agrees with the exact prediction.' };
    const failed = candidate.failed || [];
    return `<article class="pc-result-card ${candidate.detected ? 'pc-alarm' : 'pc-quiet'}"><span class="pc-small-label">${name}</span><h3>${title}</h3><p>${esc(meaning[candidate.meaning] || candidate.meaning || '')}</p><p>Reference control: <strong>${reference.detected ? 'ALARM' : 'no discrepancy'}</strong>${reference.detected ? ' · preserve this false alarm in the record.' : '.'}</p><p class="pc-help">${candidate.num_tests} parity tests · per-test α = ${Number(candidate.per_test_alpha).toPrecision(3)}</p>${failed.length ? `<details><summary>${failed.length} rejected parities</summary><ul>${failed.map(test => `<li>${esc(test.observable)}: expected ${Number(test.expected).toFixed(3)}, observed ${Number(test.observed).toFixed(3)}; p = ${Number(test.p_value).toExponential(2)}</li>`).join('')}</ul></details>` : ''}</article>`;
  }

  function renderResult(message) {
    byId('download-status').textContent = '';
    byId('download').hidden = !state.result;
    if (!state.result) {
      byId('result-tag').textContent = state.busy ? 'RUNNING' : 'NOT RUN';
      byId('result-content').innerHTML = `<p class="pc-empty">${esc(message || 'No sampled result for these controls. Run the check when you are ready.')}</p>`;
      return;
    }
    const result = state.result;
    byId('result-tag').textContent = result.status === 'verdicts' ? 'SAMPLED CHECK' : result.status === 'descriptive' ? 'DESCRIPTIVE ONLY' : 'INCOMPLETE / REFUSED';
    let content = `<p class="pc-result-route">${esc(result.label)}</p>`;
    if (result.status === 'verdicts') {
      content += `<div class="pc-result-grid">${verdictCard('FIXED FOUR', result.verdicts.fixed)}${result.verdicts.extended ? verdictCard('WITH ADDED SETTINGS', result.verdicts.extended) : ''}</div>`;
    } else {
      content += `<div class="pc-finding pc-warning"><h3>${result.status === 'descriptive' ? 'Measured values only' : 'No valid check completed'}</h3><p>${esc(result.reason || 'No usable result was returned.')} No pass or fail is claimed.</p></div>`;
      if (result.descriptive?.length) content += `<details><summary>Measured deterministic parities (descriptive)</summary><div class="pc-table-scroll"><table><thead><tr><th>Observable</th><th>Ideal reference</th><th>Measured reference</th><th>Measured candidate</th></tr></thead><tbody>${result.descriptive.map(row => `<tr><th scope="row">${esc(row.observable)}</th><td>${row.ideal_reference.toFixed(4)}</td><td>${row.measured_reference.toFixed(4)}</td><td>${row.measured_candidate.toFixed(4)}</td></tr>`).join('')}</tbody></table></div></details>`;
    }
    content += `<div class="pc-detail-grid"><span>Mapping probes: ${result.mapping ? result.mapping.passed ? 'passed (limited check)' : 'refused' : 'not completed'}</span><span>Job ID: ${esc(result.job_id || 'unavailable')}</span><span>Run: ${esc(result.run_id.slice(0,12))}</span></div>`;
    if (result.total_mismatches?.length) content += `<p class="pc-help">Returned totals differ from the requested shots for ${result.total_mismatches.length} circuits. The download keeps the actual totals.</p>`;
    content += '<p class="pc-help">The ZIP contains this run record and its contract, when available. A no-discrepancy result does not establish correctness.</p>';
    byId('result-content').innerHTML = content;
  }

  async function loadView() {
    state.loading = true;
    const request = state.capture();
    status('Computing exact predictions. No job is submitted.');
    lockControls();
    try {
      const response = await bridge.analyze(request.config);
      if (!state.acceptView(request, response)) {
        if (request.revision === state.revision) throw new Error('The analysis does not match the current controls.');
        return;
      }
      if (basis === 'revealing') {
        const row = response.selected_edit.visibility;
        basis = response.coverage.settings.find((setting, index) => index >= 4 && row.visible_by_setting[index])
          || response.coverage.settings.find((setting, index) => row.visible_by_setting[index])
          || response.coverage.settings[0];
      }
      if (!response.coverage.settings.includes(basis)) basis = response.coverage.settings[0];
      if (!axesEdited || axes.length !== response.num_qubits) { axes = basis.split(''); axesEdited = false; }
      renderView();
      status('Exact predictions ready. Select a map cell or change the measurement settings.');
    } catch (error) {
      if (request.revision !== state.revision) return;
      state.loading = false;
      state.view = null;
      status(`The analysis could not load: ${error.message}. Reload to try again.`, true);
    } finally { lockControls(); }
  }

  async function change(patch, selectedBasis) {
    rememberFocus();
    const previous = state.view;
    state.change(patch);
    renderResult('Controls changed. Run again to get a matching result and download.');
    // Remove observations immediately, including while the next prediction loads.
    renderDistribution(previous);
    if (selectedBasis) { basis = selectedBasis; axesEdited = false; }
    return loadView();
  }

  byId('example').addEventListener('change', event => change({ example: event.target.value, edit: 'auto', settings: 'none' }, 'Z'.repeat(Number(event.target.value.slice(-1)) || 2)));
  byId('edit').addEventListener('change', event => change({ edit: event.target.value }));
  byId('shots').addEventListener('input', event => {
    const previous = state.view;
    state.change({ shots: Number(event.target.value) });
    state.loading = false;
    renderResult('Shot budget changed. Finish the edit, then run again.');
    renderDistribution(previous);
    status('Finish the shot budget edit and press Tab to update the predictions.');
    lockControls();
  });
  byId('shots').addEventListener('change', () => loadView());
  byId('fixed-preset').addEventListener('click', () => change({ settings: 'none' }, state.view.fixed[0]));
  byId('stabilizer-preset').addEventListener('click', () => change({ settings: 'stabilizers' }, 'revealing'));
  byId('add-basis').addEventListener('click', () => {
    const setting = axes.join('');
    if (state.view.coverage.settings.includes(setting)) {
      basis = setting; axesEdited = false;
      renderDistribution(); renderBasisList(); renderAxes(); renderCoverage(); lockControls();
      status(`${setting} is already in your schedule. Its exact preview is shown.`);
      return;
    }
    change({ settings: [...state.view.extra, setting].join(',') }, setting);
  });
  byId('phasecheck').addEventListener('click', event => {
    const target = event.target.closest('button');
    if (!target || target.disabled || state.busy || state.loading || !state.view) return;
    const data = target.dataset;
    rememberFocus();
    if (data.tour) {
      const bell = data.tour === 'bell';
      change({ example: bell ? 'bell' : 'cluster4', settings: data.tour === 'reveal' ? 'stabilizers' : 'none', edit: 'auto' }, bell ? 'ZZ' : data.tour === 'reveal' ? 'revealing' : 'ZZZZ');
    } else if (data.cellEdit || data.edit) {
      const edit = data.cellEdit || data.edit;
      if (edit !== state.view.selected_edit.id) change({ edit }, data.cellBasis || basis);
      else if (data.cellBasis) { basis = data.cellBasis; axes = basis.split(''); axesEdited = false; renderDistribution(); renderBasisList(); renderAxes(); renderCoverage(); }
    } else if (data.basis) {
      basis = data.basis; axes = basis.split(''); axesEdited = false; renderDistribution(); renderBasisList(); renderAxes(); renderCoverage();
    } else if (data.remove) {
      const extras = extraSettings(state.config, state.view).filter(setting => setting !== data.remove);
      change({ settings: extras.join(',') || 'none' });
    } else if (data.axis) {
      const [q, axis] = data.axis.split(':'); axes[Number(q)] = axis; axesEdited = true; renderAxes();
    }
    workflow.update(state);
    if (!state.loading) restoreFocus();
  });

  byId('run').addEventListener('click', async () => {
    if (!state.canRun()) return;
    const request = state.beginRun();
    renderResult('Running one batch. Waiting for counts; no automatic retry.');
    renderDistribution(); lockControls(); status('Running the displayed configuration. Controls are locked until it returns.');
    try {
      const response = await bridge.run(request.config);
      if (!state.acceptResult(request, response)) throw new Error('The result does not match the requested configuration. It was refused.');
      renderResult(); renderDistribution();
      status('Result received. Review the execution type and the reference control before interpreting it.');
    } catch (error) {
      state.result = null;
      renderResult(`The check did not complete: ${error.message}. No result or download is current.`);
      status(`The check did not complete: ${error.message}. No automatic retry.`, true);
    } finally {
      state.busy = false;
      if (!state.result) byId('result-tag').textContent = 'NOT COMPLETED';
      lockControls();
    }
  });
  byId('download').addEventListener('click', async () => {
    if (!state.result || state.busy) return;
    const id = state.result.run_id;
    byId('download').disabled = true;
    try {
      await bridge.download(id);
      if (state.result?.run_id === id) byId('download-status').textContent = 'Download ready. In Qollab, it appears in the console below the page.';
    } catch (error) { byId('download-status').textContent = `Download unavailable: ${error.message}`; }
    finally { lockControls(); }
  });

  try {
    state.route = await bridge.info();
    byId('runtime-label').textContent = bridge.context || 'Qollab · Python bridge';
    byId('method-route').textContent = `${state.route.label}. Fixed demonstration seed ${state.route.seed}; applied only where supported by the existing runner.`;
    byId('run-policy').textContent = state.route.can_repeat ? 'Verified local simulator. Each click submits one batch. The demonstration seed is fixed.' : 'Selected backend. One attempt per Run, including failures. Stop and Run again for another batch. Counts may be descriptive only.';
    await loadView();
  } catch (error) {
    status(`The Python bridge could not load: ${error.message}. Reload to try again.`, true);
    state.loading = false; lockControls();
  }
  return state;
}
