import { html } from '../jsx.js';

export function Header({ dark, setDark }) {
  return html`
    <header className="px-5 py-5 sm:px-8 lg:px-16">
      <div className="mx-auto flex max-w-6xl items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-[var(--radius-md)] bg-[hsl(var(--primary))] text-xl font-black text-white shadow-[var(--shadow-sm)]">🚦</div>
          <div>
            <div className="text-lg font-black">SignVision Lab</div>
            <div className="text-xs font-semibold text-[hsl(var(--muted))]">MobileNetV2 recognition pipeline</div>
          </div>
        </div>
        <button onClick=${() => setDark(!dark)} className="rounded-full border border-[hsl(var(--border))] bg-[hsl(var(--card))] px-4 py-2 text-sm font-bold shadow-[var(--shadow-sm)] transition hover:scale-105">
          ${dark ? 'Light' : 'Dark'}
        </button>
      </div>
    </header>
  `;
}
