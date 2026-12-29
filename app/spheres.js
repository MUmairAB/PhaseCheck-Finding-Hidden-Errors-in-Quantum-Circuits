// Decorative measurement-axis controls. These are not reduced-state Bloch
// vectors or energy measurements; the scientific data stays in the Python core.
export function sphereSvg(qubit, axis, edited) {
  const id = `sphere-${qubit}`;
  let mesh = '';
  for (const width of [15, 31, 48, 62]) mesh += `<ellipse cx="90" cy="84" rx="${width}" ry="64"/>`;
  for (const height of [16, 34, 50]) mesh += `<ellipse cx="90" cy="84" rx="64" ry="${height}"/>`;
  const particles = Array.from({ length: 22 }, (_, i) => {
    const angle = i * 2.399963, radius = 12 + (i * 17) % 45;
    return `<circle cx="${(90 + Math.cos(angle) * radius).toFixed(2)}" cy="${(84 + Math.sin(angle) * radius).toFixed(2)}" r="${i % 4 === 0 ? 2.1 : 1.1}" class="pc-spark pc-spark-${i % 3}"/>`;
  }).join('');
  return `<svg id="axis-sphere-${qubit}" viewBox="0 0 180 165" aria-hidden="true" focusable="false" class="pc-sphere" data-sphere-axis="${axis}" data-known-edit="${edited}"><defs><radialGradient id="${id}-glass" cx="35%" cy="25%" r="75%"><stop offset="0" stop-color="#ffffff"/><stop offset=".5" stop-color="#c7f4ef" stop-opacity=".68"/><stop offset=".85" stop-color="#67cec7" stop-opacity=".55"/><stop offset="1" stop-color="#e9fbf8"/></radialGradient><radialGradient id="${id}-shade"><stop offset="0" stop-color="#8ad2c5" stop-opacity=".4"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient><linearGradient id="${id}-gold"><stop stop-color="#986315"/><stop offset=".25" stop-color="#f5d897"/><stop offset=".6" stop-color="#bf8022"/><stop offset="1" stop-color="#fde3a7"/></linearGradient></defs><ellipse cx="90" cy="151" rx="70" ry="11" fill="url(#${id}-shade)"/><circle cx="90" cy="84" r="65" fill="url(#${id}-glass)" stroke="${edited ? '#b77b28' : '#69bfb9'}" stroke-width="${edited ? '1.8' : '.8'}"/><g fill="none" stroke="#409e9b" stroke-width=".65" opacity=".45">${mesh}</g><ellipse cx="76" cy="56" rx="27" ry="16" fill="white" opacity=".32" transform="rotate(-35 76 56)"/><g class="pc-particles">${particles}</g><g class="pc-axis-ring"><ellipse cx="90" cy="84" rx="77" ry="22" fill="none" stroke="url(#${id}-gold)" stroke-width="3.6"/><ellipse cx="90" cy="84" rx="77" ry="22" fill="none" stroke="#fff5d5" stroke-width=".6"/><circle class="pc-orbit-point" cx="90" cy="84" r="3" fill="#087e72"/></g></svg>`;
}

export class MotionControl {
  constructor(root, button, media = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)')) {
    this.root = root;
    this.button = button;
    this.media = media;
    this.userPaused = false;
    button.addEventListener('click', () => { this.userPaused = !this.userPaused; this.render(); });
    media?.addEventListener?.('change', () => this.render());
    this.render();
  }
  render() {
    const reduced = Boolean(this.media?.matches), paused = reduced || this.userPaused;
    this.root.setAttribute('data-motion', paused ? 'paused' : 'playing');
    this.button.setAttribute('aria-pressed', String(paused));
    this.button.textContent = reduced ? 'Motion off · reduced motion' : paused ? 'Resume motion' : 'Pause motion';
    this.button.disabled = reduced;
  }
}
