// Qollab supplies backend. Its bridge requires callPromising for Python calls.
import * as science from 'ui_bridge';
import { mountWorkbench } from './ui.js';

function plain(value) {
  if (value && typeof value.toJs === 'function') {
    try { return value.toJs(); } finally { value.destroy?.(); }
  }
  return value;
}

await mountWorkbench({
  context: 'Qollab · selected backend · Python scientific core',
  info: async () => JSON.parse(plain(await science.backend_json.callPromising(backend))),
  analyze: async config => JSON.parse(plain(await science.analyze_json.callPromising(JSON.stringify(config)))),
  run: async config => JSON.parse(plain(await science.run_json.callPromising(backend, JSON.stringify(config)))),
  download: async id => { await science.offer_download.callPromising(id); },
});
