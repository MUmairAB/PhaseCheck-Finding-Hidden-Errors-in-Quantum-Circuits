import { escapeHtml as esc } from './model.js';

const STAGES = [
  { title: 'Choose the state to prepare.', instruction: 'Start with the intended circuit. Then see what its measurements can miss.', next: 'Choose a known edit →' },
  { title: 'Change one gate. Follow its effect.', instruction: 'The amber highlight marks your chosen edit. Compare the reference and candidate.', next: 'Explore the blind spot →' },
  { title: 'What do the fixed measurements miss?', instruction: 'Select a setting and compare its exact outcomes. A different state can still give the same distribution.', next: 'Find a revealing setting →' },
  { title: 'Make the hidden difference visible.', instruction: 'Try the stabilizer preset, or build a setting with the sphere controls.', next: 'Continue to check →' },
  { title: 'Run the check. Read the evidence.', instruction: 'Confirm the budget. Only Run sampled check submits a job. Keep the matching result ZIP.', next: 'Revisit measurements →' },
];

// Navigation never changes scientific settings or starts a job. Cards are moved,
// rather than cloned, so there is only one set of controls and one current result.
export class GuidedWorkflow {
  constructor(documentRoot) {
    this.document = documentRoot;
    this.stage = 0;
    this.furthest = 0;
    this.experiment = null;
    this.wasBusy = false;
    this.finishedRevision = null;
    this.mapOpen = false;
    this.stepButtons = [...documentRoot.querySelectorAll('button')].filter(button => button.dataset.workflow === 'step');
    this.byId('workflow-next').addEventListener('click', () => this.next());
    this.byId('workflow-back').addEventListener('click', () => this.go(this.stage - 1));
    for (const button of this.stepButtons) button.addEventListener('click', () => this.go(Number(button.dataset.step)));
    for (const button of documentRoot.querySelectorAll('button')) {
      if (button.dataset.goStep !== undefined) button.addEventListener('click', () => this.go(Number(button.dataset.goStep)));
    }
    this.byId('open-coverage').addEventListener('click', () => this.toggleMap(true));
    this.byId('close-coverage').addEventListener('click', () => this.toggleMap(false));
  }
  byId(id) { return this.document.getElementById(id); }
  ready() { return Boolean(this.experiment?.view && !this.experiment.loading && !this.experiment.busy); }
  navigationLocked() { return !this.experiment?.route || this.experiment.loading || this.experiment.busy; }
  next() {
    if (!this.ready()) return;
    const target = this.stage === 4 ? 3 : this.stage + 1;
    this.furthest = Math.max(this.furthest, target);
    this.go(target);
  }
  go(target, automatic = false) {
    if (!Number.isInteger(target) || target < 0 || target >= STAGES.length) return;
    if (!automatic && (this.navigationLocked() || target > this.furthest)) return;
    this.stage = target;
    this.furthest = Math.max(this.furthest, target);
    this.mapOpen = false;
    this.render();
    this.byId('journey-heading').focus({ preventScroll: true });
    this.byId('workflow-progress').scrollIntoView?.({ block: 'start', behavior: 'instant' });
  }
  toggleMap(open) {
    if (!this.ready() || ![2, 3].includes(this.stage)) return;
    this.mapOpen = open;
    this.renderMap();
    const target = this.byId(open ? 'coverage-heading' : 'open-coverage');
    target.focus({ preventScroll: true });
    target.scrollIntoView?.({ block: 'nearest', behavior: 'instant' });
  }
  renderMap() {
    const open = this.mapOpen && [2, 3].includes(this.stage);
    this.byId('coverage-panel').hidden = !open;
    this.byId('open-coverage').setAttribute('aria-expanded', String(open));
  }
  move(id, destination) {
    const element = this.byId(id), parent = this.byId(destination);
    if (element.parentNode !== parent) parent.append(element);
  }
  update(state) {
    const completedAttempt = this.wasBusy && !state.busy;
    this.wasBusy = state.busy;
    this.experiment = state;
    if (completedAttempt) {
      this.finishedRevision = state.revision;
      this.go(4, true);
      this.byId('result-heading').focus({ preventScroll: true });
      this.byId('result-heading').scrollIntoView?.({ block: 'nearest', behavior: 'instant' });
    } else this.render();
  }
  render() {
    if (!this.experiment) return;
    const state = this.experiment, stage = STAGES[this.stage];
    this.byId('phasecheck').setAttribute('data-stage', String(this.stage));
    for (let i = 0; i < STAGES.length; i++) this.byId(`stage-${i}`).hidden = i !== this.stage;
    this.byId('step-counter').textContent = `STEP ${this.stage + 1} OF 5`;
    this.byId('journey-heading').textContent = stage.title;
    this.byId('stage-instruction').textContent = stage.instruction;
    this.byId('stage-evidence-tag').textContent = state.busy ? 'ONE BATCH · RUNNING' : this.stage < 4 ? 'EXACT IDEAL PREVIEW' : state.result ? 'RETURNED RUN · CHECK ITS TYPE' : 'REVIEW BEFORE SUBMITTING';
    this.byId('workflow-back').disabled = this.stage === 0 || this.navigationLocked();
    const next = this.byId('workflow-next');
    next.textContent = stage.next;
    next.disabled = !this.ready();
    this.byId('workflow-summary').textContent = state.busy ? 'Waiting for this batch. No automatic retry.' : this.stage === 3 ? 'Next: choose a shot budget and run the sampled check.' : this.stage === 4 ? 'A quiet check does not prove correctness. Review the reference control.' : 'Your choices stay with you. Navigation submits nothing.';
    for (const button of this.stepButtons) {
      const index = Number(button.dataset.step);
      button.disabled = this.navigationLocked() || index > this.furthest;
      if (index === this.stage) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
      const label = index === this.stage ? 'Current' : index > this.furthest ? 'Not visited' : index === 4 ? state.result ? 'Result available' : 'Needs a run' : 'Visited';
      this.byId(`step-status-${index}`).textContent = label;
    }
    this.move('circuit-panel', ['state-circuit','edit-circuit','blind-circuit','reveal-circuit','reveal-circuit'][this.stage]);
    this.byId('reference-area').hidden = this.stage > 1;
    this.byId('candidate-area').hidden = this.stage === 0;
    this.move('distribution-panel', this.stage === 4 ? 'result-preview' : this.stage === 2 ? 'blind-preview' : 'measurement-preview');
    this.move('selected-coverage-panel', this.stage === 2 ? 'blind-coverage' : 'reveal-coverage');
    this.byId('preset-controls').hidden = this.stage !== 3;
    this.onStageChange?.();
    this.renderMap();
    this.renderContext();
  }
  renderContext() {
    const state = this.experiment, view = state.view;
    if (!view) {
      this.byId('run-review').innerHTML = '<p class="pc-help">Correct the current selection to review this configuration.</p>';
      return;
    }
    const selected = view.selected_edit.visibility, matrix = view.coverage;
    this.byId('state-description').textContent = view.num_qubits === 2 ? 'The Bell example prepares two entangled qubits. Start in Z, then compare X and Y.' : 'Hadamard gates prepare the qubits. Controlled-Z gates link neighbours in a linear cluster.';
    this.byId('state-distance').textContent = selected.input_equivalent ? 'This edit leaves the prepared state unchanged.' : `Prepared-state trace distance: ${selected.trace_distance.toFixed(3)}`;
    this.byId('circuit-qubits').textContent = `${view.num_qubits} qubits`;
    this.byId('circuit-note').textContent = this.stage === 0 ? 'This preparation starts from |0…0⟩. Measurement rotations are not shown.' : `${view.selected_edit.description}. Measurement rotations are not shown.`;
    this.byId('blind-explanation').textContent = selected.input_equivalent ? 'This edit leaves the prepared state unchanged. Choose another edit to investigate a blind spot.' : selected.visible_to_fixed ? 'At least one fixed setting can see this edit. Compare the settings to find which ones.' : 'All four fixed settings are blind to this edit. More shots in the same settings cannot reveal this ideal difference.';
    this.byId('run-review').innerHTML = `<dl class="pc-review-list"><div><dt>Reference</dt><dd>${esc(view.title)}</dd></div><div><dt>Known edit</dt><dd>${esc(view.selected_edit.description)}</dd></div><div><dt>Settings</dt><dd class="pc-mono">${matrix.settings.map(esc).join(' · ')}</dd></div><div><dt>Exact prediction</dt><dd>${selected.input_equivalent ? 'Same prepared state' : selected.visible_to_extended ? 'This schedule can see the edit' : 'This schedule is blind to the edit'}</dd></div></dl>`;
    this.byId('review-route').textContent = state.route?.label || 'Execution route not loaded.';
  }
}
