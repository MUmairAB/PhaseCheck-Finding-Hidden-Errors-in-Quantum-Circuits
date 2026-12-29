import { escapeHtml as esc } from './model.js';

const TEAL = '#006b60', COPPER = '#c17d1c', INK = '#152b35';
const text = (x, y, label, extra = '') => `<text x="${x}" y="${y}" ${extra}>${esc(label)}</text>`;

export function circuitSvg(circuit, role) {
  const edit = circuit.edit;
  const deleted = edit?.kind === 'delete';
  const slots = circuit.gates.map(gate => ({ ...gate }));
  if (deleted) slots.splice(edit.index, 0, { name: 'removed', qubits: edit.qubits, changed: true });
  // Pack gates on disjoint wires into the same visual column. Dependencies on
  // each wire retain their original order, including the known edit.
  const nextColumn = Array(circuit.qubits).fill(0);
  const columns = slots.map(gate => {
    const column = Math.max(...gate.qubits.map(q => nextColumn[q]));
    gate.qubits.forEach(q => { nextColumn[q] = column + 1; });
    return column;
  });
  const width = Math.max(280, 98 + Math.max(...nextColumn) * 48), height = 40 + circuit.qubits * 44;
  const x = i => 65 + columns[i] * 48, y = q => 29 + q * 44;
  let markup = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(role)} preparation circuit"><title>${esc(role)} preparation circuit</title><desc>${esc(slots.map(g => `${g.name} ${g.qubits?.map(q => `q${q}`).join(', ')}`).join('; '))}. Measurement rotations are not shown.</desc>`;
  for (let q = 0; q < circuit.qubits; q++) {
    markup += `<line x1="44" x2="${width - 19}" y1="${y(q)}" y2="${y(q)}" stroke="#c5d1ca"/>`;
    markup += text(5, y(q) + 4, `q${q}`, 'font-size="11" fill="#526772"');
    markup += text(width - 12, y(q) + 4, '→', 'font-size="12" fill="#526772"');
  }
  slots.forEach((gate, index) => {
    const qubits = gate.qubits || [];
    const stroke = gate.changed ? COPPER : TEAL;
    const fill = gate.changed ? '#fff0e6' : '#f1f7f3';
    if (qubits.length > 1) markup += `<line x1="${x(index)}" x2="${x(index)}" y1="${y(Math.min(...qubits))}" y2="${y(Math.max(...qubits))}" stroke="${stroke}" stroke-width="1.6"/>`;
    qubits.forEach((q, position) => {
      if (gate.name === 'cz' || (gate.name === 'cx' && position === 0)) {
        markup += `<circle cx="${x(index)}" cy="${y(q)}" r="4" fill="${stroke}"/>`;
      } else if (gate.name === 'cx') {
        markup += `<circle cx="${x(index)}" cy="${y(q)}" r="10" fill="white" stroke="${stroke}" stroke-width="1.6"/><path d="M${x(index)-7},${y(q)}h14 M${x(index)},${y(q)-7}v14" stroke="${stroke}" stroke-width="1.6"/>`;
      } else {
        markup += `<rect x="${x(index)-13}" y="${y(q)-12}" width="26" height="24" rx="4" fill="${fill}" stroke="${stroke}" ${gate.name === 'removed' ? 'stroke-dasharray="3 2"' : ''}/>`;
        markup += text(x(index), y(q)+4, gate.name === 'removed' ? '×' : gate.name.toUpperCase(), `text-anchor="middle" font-size="11" fill="${stroke}"`);
      }
    });
    if (gate.changed) markup += text(x(index), height - 3, gate.name === 'removed' ? 'deleted' : 'edit', 'text-anchor="middle" font-size="8" fill="#ad6710"');
  });
  return `${markup}</svg>`;
}

export function distributionRows(distribution, result) {
  const observed = role => result?.counts?.find(entry => entry.role === role && entry.basis === distribution.basis)?.counts;
  const referenceCounts = observed('reference'), candidateCounts = observed('candidate');
  const total = counts => counts ? Object.values(counts).reduce((a, b) => a + b, 0) : 0;
  const referenceTotal = total(referenceCounts), candidateTotal = total(candidateCounts);
  return Object.keys(distribution.reference).sort().map(outcome => ({
    outcome, reference: distribution.reference[outcome], candidate: distribution.candidate[outcome],
    referenceCount: referenceCounts && referenceTotal > 0 ? (referenceCounts[outcome] || 0) : null,
    candidateCount: candidateCounts && candidateTotal > 0 ? (candidateCounts[outcome] || 0) : null,
    referenceFrequency: referenceTotal > 0 ? (referenceCounts[outcome] || 0) / referenceTotal : null,
    candidateFrequency: candidateTotal > 0 ? (candidateCounts[outcome] || 0) / candidateTotal : null,
    referenceTotal, candidateTotal,
  }));
}

export function distributionSvg(rows, basis) {
  const width = Math.max(600, rows.length * 32), height = 238;
  const left = 48, right = width - 14, bottom = 197, top = 24;
  const peak = Math.max(...rows.flatMap(row => [row.reference, row.candidate, row.referenceFrequency || 0, row.candidateFrequency || 0]));
  const maximum = [0.0625, 0.125, 0.25, 0.5, 0.75, 1].find(value => value >= peak - 1e-12) || 1;
  const y = value => bottom - value / maximum * (bottom - top);
  const groupWidth = (right - left) / rows.length, barWidth = Math.min(24, groupWidth * .32);
  let markup = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Exact probabilities and returned frequencies in ${esc(basis)}"><title>${esc(basis)} measurement outcomes</title><desc>Paired bars share one probability scale. The values table lists every outcome.</desc>`;
  markup += text(left, 12, 'PROBABILITY / FREQUENCY', 'font-size="8" fill="#526772"');
  for (let tick = 0; tick <= 4; tick++) {
    const value = maximum * tick / 4;
    markup += `<line x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}" stroke="#e3e9e5"/>`;
    markup += text(left-8, y(value)+3, Number(value.toPrecision(3)).toString(), 'text-anchor="end" font-size="9" fill="#526772"');
  }
  rows.forEach((row, index) => {
    const center = left + groupWidth * (index+.5);
    ['reference', 'candidate'].forEach((role, side) => {
      const centerX = center + (side ? 1 : -1) * (barWidth/2 + 1.5);
      const color = side ? COPPER : TEAL;
      const height = Math.max(0, bottom - y(row[role]));
      markup += `<rect x="${centerX-barWidth/2}" y="${y(row[role])}" width="${barWidth}" height="${height}" rx="1" fill="${color}" opacity=".8"><title>${esc(role)} ${row.outcome}: ${row[role].toFixed(6)}</title></rect>`;
      const frequency = row[`${role}Frequency`];
      if (frequency !== null) {
        const cy = y(frequency);
        markup += side ? `<circle cx="${centerX}" cy="${cy}" r="3" fill="white" stroke="${color}" stroke-width="1.5"/>` : `<path d="M${centerX},${cy-4}l4,4 -4,4 -4,-4Z" fill="white" stroke="${color}" stroke-width="1.5"/>`;
      }
    });
    markup += text(center, bottom+17, row.outcome, `text-anchor="middle" font-size="${rows.length > 16 ? 7 : 9}" fill="${INK}"`);
  });
  return markup + text((left+right)/2, height-3, 'OUTCOME · q0 ON THE RIGHT', 'text-anchor="middle" font-size="8" fill="#526772"') + '</svg>';
}

export function valuesTable(rows) {
  const number = value => value === null ? '—' : value.toFixed(6);
  return `<table><caption>Exact probabilities and counts; no missing value is zero.</caption><thead><tr><th>Outcome</th><th>Reference p</th><th>Candidate p</th><th>Ref. count / total</th><th>Cand. count / total</th></tr></thead><tbody>${rows.map(row => `<tr><th scope="row">${row.outcome}</th><td>${number(row.reference)}</td><td>${number(row.candidate)}</td><td>${row.referenceCount === null ? '—' : `${row.referenceCount} / ${row.referenceTotal}`}</td><td>${row.candidateCount === null ? '—' : `${row.candidateCount} / ${row.candidateTotal}`}</td></tr>`).join('')}</tbody></table>`;
}
