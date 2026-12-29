export const initialConfig = () => ({ example: 'cluster4', settings: 'none', edit: 'auto', shots: 1024 });

export function configKey(config) {
  return JSON.stringify([config.example, config.settings, config.edit, config.shots]);
}

// Both bridge responses must match the captured request and the current controls.
export class ExperimentState {
  constructor() {
    this.config = initialConfig();
    this.revision = 0;
    this.view = null;
    this.result = null;
    this.busy = false;
    this.loading = true;
    this.attempted = false;
    this.route = null;
  }
  change(patch) {
    this.config = { ...this.config, ...patch };
    this.revision += 1;
    this.result = null;
    this.view = null;
    this.loading = true;
  }
  capture() { return { revision: this.revision, config: { ...this.config } }; }
  matches(request, response) {
    return request.revision === this.revision && configKey(request.config) === configKey(this.config)
      && response?.config && configKey(response.config) === configKey(request.config);
  }
  acceptView(request, response) {
    if (!this.matches(request, response)) return false;
    this.view = response;
    this.loading = false;
    return true;
  }
  canRun() {
    return Boolean(this.route && this.view && !this.loading && !this.busy
      && (!this.attempted || this.route.can_repeat));
  }
  beginRun() {
    if (!this.canRun()) throw new Error('This configuration is not ready to run.');
    this.result = null;
    this.busy = true;
    this.attempted = true;
    return this.capture();
  }
  acceptResult(request, response) {
    if (!this.matches(request, response) || !response.run_id) return false;
    this.result = response;
    return true;
  }
}

export function cellState(row, index) {
  return row.input_equivalent ? 'equivalent' : row.visible_by_setting[index] ? 'visible' : 'blind';
}

export function finding(view, basis) {
  const row = view.selected_edit.visibility;
  const visible = row.visible_by_setting[view.coverage.settings.indexOf(basis)];
  if (row.input_equivalent) return { tone: '', title: 'Same prepared state', text: 'This edit leaves this input state unchanged, up to global phase. It is not a blind-spot example.' };
  if (!visible) return { tone: 'pc-warning', title: `Different state. Same ${basis} outcomes.`, text: row.visible_to_extended ? 'This setting is blind to the selected edit. Another setting in your schedule reveals it.' : 'Every setting in this schedule is blind to the selected edit. A quiet test would not establish correctness.' };
  return { tone: 'pc-revealed', title: `${basis} reveals this edit.`, text: 'The exact ideal distributions differ. Run the sampled check to see what this shot budget detects.' };
}

export function extraSettings(config, view) {
  if (config.settings === 'none') return [];
  if (config.settings === 'stabilizers') return [...view.stabilizers];
  return config.settings.split(',');
}

export const escapeHtml = value => String(value).replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[character]);
