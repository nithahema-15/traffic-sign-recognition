import React from 'https://esm.sh/react@19.2.0';
import { html } from './jsx.js';

export function Providers({ children }) {
  const [dark, setDark] = React.useState(false);
  React.useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);
  return html`<div>${React.cloneElement(children, { dark, setDark })}</div>`;
}
