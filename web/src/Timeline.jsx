import React, { useRef, useState } from 'react';
import { COLORS, ORDER } from './mix';
import { useWidth } from './useWidth';
import { ChartFrame } from './ui';

const INK = '#16201d';
const GREEN = '#1d6b52';
const H = 240;
const M = { l: 46, r: 14, t: 12, b: 30 };

const percent = (v) => `${Math.round(v * 100)}%`;
const two = (v) => v.toFixed(2);
const tickNum = (v) => String(+v.toFixed(2)); // 0.6, not 0.60

export const TABS = [
  { id: 'emotions', label: 'Emotions' },
  { id: 'tension', label: 'Tension' },
  { id: 'change', label: 'Change since the start' },
  { id: 'affect', label: 'Pleasant and energetic' },
];

function niceStep(span, count) {
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * mag;
}

function ticks(lo, hi, count) {
  const step = niceStep(hi - lo, count);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

function nearest(frames, time) {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timestamp < time) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].timestamp - time) <= Math.abs(frames[lo].timestamp - time)) lo -= 1;
  return lo;
}

// Contiguous runs of frames where get() has a value.
function runs(frames, get) {
  const out = [];
  let cur = [];
  frames.forEach((f, i) => {
    if (get(f) == null) {
      if (cur.length) out.push(cur);
      cur = [];
    } else cur.push(i);
  });
  if (cur.length) out.push(cur);
  return out;
}

function config(tab, frames) {
  if (tab === 'emotions') return { kind: 'stack', domain: [0, 1], fmt: percent, tick: percent, series: ORDER.map((e) => ({ name: e, get: (f) => f.emotion_probs?.[e] ?? null, color: COLORS[e] })) };
  if (tab === 'tension') {
    const top = Math.max(0.1, ...frames.map((f) => Math.max(f.mob_score ?? 0, f.trend_score ?? 0)));
    return {
      kind: 'lines',
      domain: [0, Math.ceil(top * 10) / 10],
      fmt: two,
      tick: tickNum,
      series: [
        { name: 'Tension', get: (f) => f.mob_score, color: INK },
        { name: 'Average of recent readings', get: (f) => f.trend_score, color: GREEN, dash: '6 4' },
      ],
    };
  }
  if (tab === 'change') return { kind: 'lines', domain: [0, 1], fmt: two,
      tick: tickNum, series: [{ name: 'Change since the start', get: (f) => f.drift, color: INK }] };
  return {
    kind: 'lines',
    domain: [-1, 1],
    fmt: two,
      tick: tickNum,
    series: [
      { name: 'Pleasant', get: (f) => f.valence, color: INK },
      { name: 'Energetic', get: (f) => f.arousal, color: GREEN, dash: '6 4' },
    ],
  };
}

export function Timeline({ frames, tab, t, onSeek }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState(null); // time under the pointer
  const [focused, setFocused] = useState(false);
  const dragging = useRef(false);
  const cfg = config(tab, frames);
  const end = frames.length ? frames[frames.length - 1].timestamp : 1;
  const iw = width - M.l - M.r;
  const ih = H - M.t - M.b;
  const x = (time) => M.l + (end ? (time / end) * iw : 0);
  const [d0, d1] = cfg.domain;
  const y = (v) => M.t + ih - ((v - d0) / (d1 - d0)) * ih;
  const interactive = !!onSeek;

  const timeAt = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.min(end, Math.max(0, ((e.clientX - box.left - M.l) / iw) * end));
  };
  const shown = hover ?? (focused ? t : null);
  const shownFrame = shown == null ? null : frames[nearest(frames, shown)];

  const onKey = (e) => {
    const step = e.shiftKey ? 1 : 0.2;
    const next = { ArrowRight: t + step, ArrowUp: t + step, ArrowLeft: t - step, ArrowDown: t - step, Home: 0, End: end }[e.key];
    if (next == null) return;
    e.preventDefault();
    onSeek(Math.min(end, Math.max(0, next)));
  };

  const line = (idx, get) => idx.map((i, k) => `${k ? 'L' : 'M'}${x(frames[i].timestamp).toFixed(1)},${y(get(frames[i])).toFixed(1)}`).join('');
  const yTicks = cfg.kind === 'stack' ? [0, 0.25, 0.5, 0.75, 1] : ticks(d0, d1, 4);
  const xTicks = ticks(0, end, Math.max(3, Math.floor(iw / 70)));

  const stack = () => {
    const bands = [];
    runs(frames, (f) => f.emotion_probs).forEach((run) => {
      const base = run.map(() => 0);
      cfg.series.forEach((s) => {
        const lo = [...base];
        run.forEach((fi, k) => {
          base[k] += s.get(frames[fi]);
        });
        const top = run.map((fi, k) => `${x(frames[fi].timestamp).toFixed(1)},${y(base[k]).toFixed(1)}`);
        const bottom = run.map((fi, k) => `${x(frames[fi].timestamp).toFixed(1)},${y(lo[k]).toFixed(1)}`).reverse();
        bands.push(<path key={`${s.name}-${run[0]}`} d={`M${top.join('L')}L${bottom.join('L')}Z`} fill={s.color} stroke="#fff" strokeWidth="2" strokeLinejoin="round" />);
      });
    });
    return bands;
  };

  const tooltipLeft = shown == null ? 0 : x(shown) > width * 0.6 ? x(shown) - 190 : x(shown) + 12;
  const table = {
    head: ['Time (s)', ...cfg.series.map((s) => s.name)],
    rows: frames.map((f) => [f.timestamp.toFixed(1), ...cfg.series.map((s) => (s.get(f) == null ? 'no value' : cfg.fmt(s.get(f))))]),
  };

  return (
    <ChartFrame head={table.head} rows={table.rows} label="Timeline">
      <ul className="legend">
        {cfg.series.map((s) => (
          <li key={s.name}>
            <svg width="22" height="10" aria-hidden="true">
              {cfg.kind === 'stack' ? (
                <rect x="0" y="1" width="22" height="8" rx="2" fill={s.color} />
              ) : (
                <line x1="0" x2="22" y1="5" y2="5" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} />
              )}
            </svg>
            {s.name}
          </li>
        ))}
      </ul>
      <div
        ref={ref}
        className={`timeline${interactive ? ' interactive' : ''}`}
        role={interactive ? 'slider' : 'img'}
        tabIndex={interactive ? 0 : undefined}
        aria-label={interactive ? 'Position in the video' : 'Timeline'}
        aria-valuemin={interactive ? 0 : undefined}
        aria-valuemax={interactive ? end : undefined}
        aria-valuenow={interactive ? t : undefined}
        aria-valuetext={interactive ? `${t.toFixed(1)} seconds` : undefined}
        onKeyDown={interactive ? onKey : undefined}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onPointerDown={(e) => {
          if (!interactive) return;
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          onSeek(timeAt(e));
        }}
        onPointerMove={(e) => {
          setHover(timeAt(e));
          if (dragging.current) onSeek(timeAt(e));
        }}
        onPointerUp={() => {
          dragging.current = false;
        }}
        onPointerLeave={() => setHover(null)}
      >
        <svg width={width} height={H} aria-hidden="true">
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={M.l} x2={M.l + iw} y1={y(v)} y2={y(v)} className="grid" />
              <text x={M.l - 8} y={y(v) + 4} textAnchor="end" className="tick">
                {cfg.tick(v)}
              </text>
            </g>
          ))}
          {xTicks.map((v) => (
            <text key={v} x={x(v)} y={M.t + ih + 16} textAnchor="middle" className="tick">
              {v}
            </text>
          ))}
          <text x={M.l + iw / 2} y={H - 2} textAnchor="middle" className="axis-title">
            Time (s)
          </text>
          {cfg.kind === 'stack'
            ? stack()
            : cfg.series.map((s) =>
                runs(frames, s.get).map((run) => (
                  <path key={`${s.name}-${run[0]}`} d={line(run, s.get)} fill="none" stroke={s.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={s.dash} />
                )),
              )}
          {shown != null && <line x1={x(shown)} x2={x(shown)} y1={M.t} y2={M.t + ih} className="pointer-line" />}
          <line x1={x(t)} x2={x(t)} y1={M.t} y2={M.t + ih} className="playhead" />
          <circle cx={x(t)} cy={M.t} r="5" className="playhead-dot" />
        </svg>
        {shownFrame && (
          <div className="tooltip" style={{ left: Math.max(0, tooltipLeft), top: M.t }}>
            <strong>{shownFrame.timestamp.toFixed(1)} s</strong>
            {shownFrame.n_faces === 0 ? (
              <p>No faces</p>
            ) : (
              <ul>
                {cfg.series.map((s) => (
                  <li key={s.name}>
                    <svg width="14" height="8" aria-hidden="true">
                      <line x1="0" x2="14" y1="4" y2="4" stroke={s.color} strokeWidth="3" />
                    </svg>
                    <b>{s.get(shownFrame) == null ? 'no value' : cfg.fmt(s.get(shownFrame))}</b>
                    <span>{s.name}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </ChartFrame>
  );
}
