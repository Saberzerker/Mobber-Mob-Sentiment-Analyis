import React, { useState } from 'react';
import { COLORS, ORDER, pct } from './mix';

export function Swatch({ emotion }) {
  return <span className="swatch" style={{ background: COLORS[emotion] }} aria-hidden="true" />;
}

// One bar: it runs from zero to its value, and the number sits at its tip.
function Bar({ value, max = 1, color, text }) {
  const share = `${(value / max) * 100}%`;
  return (
    <span className="bar-track">
      <span className="bar-inner">
        <span className="bar-fill" style={{ width: share, background: color }} />
        <span className="bar-value" style={{ left: `calc(${share} + 0.4rem)` }}>
          {text}
        </span>
      </span>
    </span>
  );
}

// Six labelled bars for one emotion mix. The name and the number are always printed.
export function EmotionBars({ mix }) {
  return (
    <ul className="bars">
      {ORDER.map((e) => (
        <li key={e}>
          <span className="bar-name">{e}</span>
          <Bar value={mix[e]} color={COLORS[e]} text={pct(mix[e])} />
        </li>
      ))}
    </ul>
  );
}

// Chart or table: every chart can be read as a table.
export function ChartFrame({ head, rows, children, label }) {
  const [table, setTable] = useState(false);
  return (
    <div className="chart-frame">
      <button type="button" className="link-btn table-toggle" aria-pressed={table} onClick={() => setTable(!table)}>
        {table ? 'Show as chart' : 'Show as table'}
      </button>
      {table ? (
        <div className="table-wrap" tabIndex={0} role="region" aria-label={`${label} as a table`}>
          <table>
            <thead>
              <tr>
                {head.map((h) => (
                  <th key={h} scope="col">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i}>
                  {r.map((c, j) => (
                    <td key={j}>{c}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        children
      )}
    </div>
  );
}

export function Measured({ children }) {
  return (
    <details className="measured b-measured">
      <summary>How this was measured</summary>
      <div>{children}</div>
    </details>
  );
}

// Horizontal bars from zero, one colour, each value printed at the end.
export function BarRows({ rows, max, fmt, color = '#1d6b52' }) {
  return (
    <ul className="bars wide">
      {rows.map((r) => (
        <li key={r.name}>
          <span className="bar-name">{r.name}</span>
          <Bar value={r.value} max={max} color={color} text={fmt(r.value)} />
        </li>
      ))}
    </ul>
  );
}

export function Missing({ file }) {
  return <p className="note">Not available yet: {file} has not been written, so this part is left out.</p>;
}
