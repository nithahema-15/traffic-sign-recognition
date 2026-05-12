import { html } from './jsx.js';
import { Header } from './components/Header.js';

const steps = [
  ['Download', 'Google Drive dataset fetched automatically with gdown'],
  ['Prepare', 'Images resized to 224x224 and split into train validation test'],
  ['Train', 'MobileNetV2 transfer learning with Adam and checkpoints'],
  ['Evaluate', 'Accuracy precision recall F1 confusion matrix and accuracy plot'],
  ['Export', 'TensorFlow SavedModel and ONNX model generated'],
  ['Predict', 'Streamlit image upload returns traffic sign class']
];

export function App({ dark, setDark }) {
  return html`
    <main className="min-h-screen soft-grid">
      <${Header} dark=${dark} setDark=${setDark} />
      <section className="px-5 py-8 sm:px-8 lg:px-16">
        <div className="mx-auto max-w-6xl">
          <div className="card overflow-hidden">
            <div className="grid gap-0 lg:grid-cols-[1.15fr_.85fr]">
              <div className="p-7 sm:p-10">
                <span className="inline-flex rounded-full bg-[hsl(var(--primary)/.12)] px-4 py-2 text-sm font-bold text-[hsl(var(--primary))]">TensorFlow Traffic Sign Recognition</span>
                <h1 className="mt-6 text-4xl font-black tracking-tight sm:text-6xl">Train, evaluate, export, and predict traffic signs.</h1>
                <p className="mt-5 max-w-2xl text-lg leading-8 text-[hsl(var(--muted))]">A complete VS Code runnable Python project using MobileNetV2, TensorFlow, ONNX export, automated dataset handling, and Streamlit inference.</p>
                <div className="mt-8 grid gap-3 sm:grid-cols-2">
                  <div className="rounded-[var(--radius-md)] border border-[hsl(var(--border))] p-4">
                    <div className="text-3xl font-black text-[hsl(var(--primary))]">25</div>
                    <div className="text-sm font-semibold text-[hsl(var(--muted))]">Training epochs</div>
                  </div>
                  <div className="rounded-[var(--radius-md)] border border-[hsl(var(--border))] p-4">
                    <div className="text-3xl font-black text-[hsl(var(--secondary))]">224×224</div>
                    <div className="text-sm font-semibold text-[hsl(var(--muted))]">Input resolution</div>
                  </div>
                </div>
              </div>
              <div className="bg-[hsl(var(--foreground))] p-7 text-white sm:p-10">
                <h2 className="text-xl font-black">Run commands</h2>
                <div className="mt-5 space-y-4 text-sm">
                  <pre className="overflow-auto rounded-[var(--radius-md)] bg-black/40 p-4">pip install -r requirements.txt</pre>
                  <pre className="overflow-auto rounded-[var(--radius-md)] bg-black/40 p-4">python src/train.py</pre>
                  <pre className="overflow-auto rounded-[var(--radius-md)] bg-black/40 p-4">streamlit run app.py</pre>
                </div>
              </div>
            </div>
          </div>
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            ${steps.map((step, index) => html`<div key=${step[0]} className="card p-5 transition hover:-translate-y-1" style=${{ transition: 'var(--transition-smooth)' }}>
              <div className="flex h-11 w-11 items-center justify-center rounded-full bg-[hsl(var(--primary)/.12)] font-black text-[hsl(var(--primary))]">${index + 1}</div>
              <h3 className="mt-4 text-lg font-black">${step[0]}</h3>
              <p className="mt-2 text-sm leading-6 text-[hsl(var(--muted))]">${step[1]}</p>
            </div>`)}
          </div>
        </div>
      </section>
    </main>
  `;
}
