import React, { useState } from 'react';
import { COLORS, ORDER, medianFaceWidth, pct } from './mix';
import { BarRows, ChartFrame, Measured, Missing, Swatch } from './ui';
import { useWidth } from './useWidth';
import { clips, controls, sequence, smallFaces, student } from './results';

const SIZES = ['48', '32', '24', '16', '12'];
const sizeKey = (s) => (s === '48' ? 'clean' : `${s} px`);

function ClearFace() {
  const clean = smallFaces?.conditions.clean;
  const [cell, setCell] = useState(null);
  const guess = smallFaces?.majority_class_guess;
  const rows = [
    { name: 'Student (the shipped model)', value: student.best_val.accuracy },
    { name: 'Teacher (bigger model)', value: student.teacher_val.accuracy },
    ...(guess ? [{ name: `Always guess ${guess.always}`, value: guess.accuracy }] : []),
  ];
  const labels = smallFaces?.labels || [];
  const order = ORDER.map((e) => labels.indexOf(e));
  const share = (r, c) => clean.confusion_matrix[r][c] / clean.confusion_matrix[r].reduce((a, b) => a + b, 0);
  const sentence = cell
    ? `Of 100 ${labels[cell.r]} faces, it called ${Math.round(share(cell.r, cell.c) * 100)} ${labels[cell.c]}.`
    : 'Hover or focus a cell to read it as a sentence.';
  const table = clean && {
    head: ['True emotion', ...order.map((c) => `called ${labels[c]}`)],
    rows: order.map((r) => [labels[r], ...order.map((c) => clean.confusion_matrix[r][c])]),
  };

  return (
    <div className="block">
      <div className="b-head">
      <h3>Can it read a clear face?</h3>
      <p className="answer">
        On clear faces the student is right {pct(student.best_val.accuracy, 1)} of the time and the teacher {pct(student.teacher_val.accuracy, 1)}.
        {guess && ` Always guessing ${guess.always} would be right ${pct(guess.accuracy, 1)}.`}
      </p>
      <p className="caveat">
        These scores are on the FER2013 validation images, which were also used to choose the model, so they are a little generous.{controls && ` ${controls.validation_photos_also_in_training} of the ${controls.student.all.n.toLocaleString('en')} are exact copies of training images: without them the student gets ${pct(controls.student.new.accuracy, 1)} and the teacher ${pct(controls.teacher.new.accuracy, 1)}.`} The final test images have not been used yet.
      </p>
      </div>
      <div className="b-chart">
      <ChartFrame head={['Reader', 'Accuracy']} rows={rows.map((r) => [r.name, pct(r.value, 1)])} label="Accuracy on clear faces">
        <BarRows rows={rows} max={1} fmt={(v) => pct(v, 1)} />
      </ChartFrame>
      {clean ? (
        <>
          <h4>Which emotions does it mix up?</h4>
          <p className="note">Each row is the true emotion. Each cell shows how many of 100 faces of that emotion the student called by the column's name. Darker means more.</p>
          <ChartFrame head={table.head} rows={table.rows} label="Confusion grid">
            <div className="confusion" role="table" aria-label="True emotion against the emotion it was called">
              <div className="c-row" role="row">
                <span className="corner" role="columnheader">
                  True \ called
                </span>
                {order.map((c) => (
                  <span className="c-col" role="columnheader" key={c}>
                    <Swatch emotion={labels[c]} /> {labels[c]}
                  </span>
                ))}
              </div>
              {order.map((r) => (
                <div className="c-row" role="row" key={r}>
                  <span className="c-rowhead" role="rowheader">
                    <Swatch emotion={labels[r]} /> {labels[r]}
                  </span>
                  {order.map((c) => (
                    <span
                      key={c}
                      role="cell"
                      tabIndex={0}
                      className={`c-cell${r === c ? ' diag' : ''}`}
                      style={{ background: `color-mix(in srgb, #3f9d7c ${Math.round(share(r, c) * 100)}%, #fff)` }}
                      onMouseEnter={() => setCell({ r, c })}
                      onFocus={() => setCell({ r, c })}
                      aria-label={`Of 100 ${labels[r]} faces, it called ${Math.round(share(r, c) * 100)} ${labels[c]}`}
                    >
                      {Math.round(share(r, c) * 100)}
                    </span>
                  ))}
                </div>
              ))}
            </div>
            <p className="sentence grid-sentence" aria-live="polite">{sentence}</p>
          </ChartFrame>
        </>
      ) : (
        <Missing file="results/small_faces.json" />
      )}
      </div>
      <Measured>
        <p>
          Data: FER2013 validation images, disgust left out{clean ? ` (${clean.n} faces)` : ''}. Student and teacher: results/student.json, made by <code>python -m scripts.train_student</code>. Grid and the simple guess: results/small_faces.json, made by <code>python -m scripts.check_small_faces</code>.
        </p>
      </Measured>
    </div>
  );
}

function SmallFaces({ samples }) {
  const [ref, width] = useWidth(560);
  const [i, setI] = useState(0);
  if (!smallFaces) {
    return (
      <div className="block" id="small-faces">
        <h3>What happens when faces get small?</h3>
        <Missing file="results/small_faces.json" />
      </div>
    );
  }
  const c = smallFaces.conditions;
  const guess = smallFaces.majority_class_guess;
  const size = SIZES[i];
  const acc = c[sizeKey(size)].accuracy;
  const blur = c['motion blur'];
  const H = 230;
  const M = { l: 46, r: 14, t: 16, b: 36 };
  const iw = width - M.l - M.r;
  const slots = SIZES.length + 0.8; // the blur result sits apart from the size line
  const x = (k) => M.l + ((k + 0.3) / slots) * iw;
  // A width in px placed between the plotted sizes (they are evenly spaced, not to scale).
  const xAt = (px) => {
    const sizes = SIZES.map(Number);
    if (px >= sizes[0]) return x(0);
    if (px <= sizes[sizes.length - 1]) return x(sizes.length - 1);
    const k = sizes.findIndex((v, j) => px <= v && px > sizes[j + 1]);
    return x(k + (sizes[k] - px) / (sizes[k] - sizes[k + 1]));
  };
  const marks = samples
    .map((smp) => ({ label: smp.label, px: medianFaceWidth(smp.result.frames, smp.width) }))
    .filter((m) => m.px != null);
  const y = (v) => M.t + (H - M.t - M.b) * (1 - v);
  const pts = SIZES.map((s, k) => [x(k), y(c[sizeKey(s)].accuracy)]);
  const bx = x(SIZES.length - 1 + 1.3);
  const examples = smallFaces.sample;
  const table = {
    head: ['Condition', 'Accuracy', 'Macro F1', 'Faces'],
    rows: Object.entries(c).map(([name, v]) => [name, pct(v.accuracy, 1), v.macro_f1.toFixed(3), v.n]),
  };

  return (
    <div className="block" id="small-faces">
      <div className="b-head">
      <h3>What happens when faces get small?</h3>
      <p className="answer">
        Accuracy falls as faces shrink. The same faces at {SIZES[SIZES.length - 1]} px wide are read correctly {pct(c[sizeKey(SIZES[SIZES.length - 1])].accuracy, 1)} of the time, against {pct(guess.accuracy, 1)} for always guessing {guess.always}.
        Motion blur is its own problem: {pct(blur.accuracy, 1)}.
      </p>
      </div>
      <div className="b-chart">
      <ChartFrame head={table.head} rows={table.rows} label="Accuracy by face size">
        <div ref={ref} className="small-chart">
          <svg width={width} height={H} role="img" aria-label="Accuracy by face width in pixels, with the simple guess as a reference line">
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={M.l} x2={M.l + iw} y1={y(v)} y2={y(v)} className="grid" />
                <text x={M.l - 8} y={y(v) + 4} textAnchor="end" className="tick">
                  {pct(v)}
                </text>
              </g>
            ))}
            <line x1={M.l} x2={M.l + iw} y1={y(guess.accuracy)} y2={y(guess.accuracy)} className="reference" />
            <text x={M.l + iw} y={y(guess.accuracy) + 16} textAnchor="end" className="ref-label">
              Always guess {guess.always}: {pct(guess.accuracy, 1)}
            </text>
            {marks.map((m, k) => (
              <g key={m.label}>
                <line x1={xAt(m.px)} x2={xAt(m.px)} y1={M.t + 14 * k} y2={y(0)} className="size-mark" />
                <text x={xAt(m.px) + 5} y={M.t + 14 * k + 9} className="ref-label">
                  {m.label}: median face {Math.round(m.px)} px
                </text>
              </g>
            ))}
            <path d={pts.map((p, k) => `${k ? 'L' : 'M'}${p[0]},${p[1]}`).join('')} fill="none" stroke="#16201d" strokeWidth="2" strokeLinejoin="round" />
            {pts.map((p, k) => (
              <g key={SIZES[k]}>
                <circle cx={p[0]} cy={p[1]} r="4" fill="#16201d" stroke="#fff" strokeWidth="2" />
                <circle cx={p[0]} cy={p[1]} r="14" fill="transparent" style={{ cursor: 'pointer' }} onClick={() => setI(k)} />
                <text x={p[0]} y={H - M.b + 18} textAnchor="middle" className="tick">
                  {SIZES[k]} px
                </text>
              </g>
            ))}
            <rect x={bx - 5} y={y(blur.accuracy) - 5} width="10" height="10" fill="#fff" stroke="#16201d" strokeWidth="2" />
            <text x={bx} y={y(blur.accuracy) - 12} textAnchor="middle" className="ref-label">
              {pct(blur.accuracy, 1)}
            </text>
            <text x={bx} y={H - M.b + 18} textAnchor="middle" className="tick">
              Motion blur
            </text>
            <g className="selected-point" style={{ transform: `translate(${pts[i][0]}px, ${pts[i][1]}px)` }}>
              <circle r="8" fill="#1d5c46" stroke="#fff" strokeWidth="2" />
            </g>
            <text x={M.l + iw / 2} y={H - 2} textAnchor="middle" className="axis-title">
              Face width (px), shrunk and enlarged back
            </text>
          </svg>
        </div>
      </ChartFrame>
      <div className="slider-row" style={{ marginLeft: x(0) - 11, width: x(SIZES.length - 1) - x(0) + 22 }}>
        <label htmlFor="size-slider">Face width: <strong>{size} px</strong></label>
        <input
          id="size-slider"
          type="range"
          min="0"
          max={SIZES.length - 1}
          step="1"
          value={i}
          aria-valuetext={`${size} pixels`}
          onChange={(e) => setI(+e.target.value)}
        />
        <div className="slider-ticks" aria-hidden="true">
          {SIZES.map((s, k) => (
            <span key={s} style={{ left: x(k) - x(0) + 11 }}>
              {s}
            </span>
          ))}
        </div>
      </div>
      <p className="sentence" aria-live="polite">
        At {size} px wide, the face reader is right {pct(acc, 1)} of the time. Always guessing {guess.always} would be right {pct(guess.accuracy, 1)}.
      </p>
      {examples?.length > 0 && (
        <>
          <h4>The same {examples.length} example faces at this size</h4>
          <ul className="examples">
            {examples.map((e) => {
              const read = e.by_size[size].predicted;
              const right = read === e.true_emotion;
              return (
                <li key={e.dataset_index}>
                  <svg className="mark" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                    {right ? <path d="M2 8.5l4 4 8-9" fill="none" stroke="#1d5c46" strokeWidth="2.5" /> : <path d="M3 3l10 10M13 3L3 13" fill="none" stroke="#8a1b14" strokeWidth="2.5" />}
                  </svg>
                  <Swatch emotion={e.true_emotion} /> {e.true_emotion}, read as <Swatch emotion={read} /> {read} ({right ? 'right' : 'wrong'})
                </li>
              );
            })}
          </ul>
        </>
      )}
      </div>
      <Measured>
        <p>
          Data: FER2013 validation images, disgust left out ({c.clean.n} faces). {smallFaces.note} File: results/small_faces.json, made by <code>python -m scripts.check_small_faces</code>.
        </p>
      </Measured>
    </div>
  );
}

function Forecast({ samples }) {
  const m = sequence.test.latent_mse;
  const rows = [
    { name: 'Forecaster', value: m.lstm.pooled },
    { name: 'Plain average of the last readings', value: m.window_mean.pooled },
    { name: 'No change (repeat the last reading)', value: m.repeat_last.pooled },
  ];
  const lower = (a, b, digits = 0) => ((1 - a / b) * 100).toFixed(digits);
  const fps = samples[0]?.result.summary.sample_fps;
  const step = fps ? +(1 / fps).toFixed(2) : null;
  const events = sequence.test.lstm_minus_repeat_last_mse.n_event_groups;
  return (
    <div className="block">
      <div className="b-head">
      <h3>Can it guess what comes next?</h3>
      <p className="answer">
        Its forecast error is {m.lstm.pooled.toFixed(3)}. That is {lower(m.lstm.pooled, m.repeat_last.pooled)}% lower than no change, but only {lower(m.lstm.pooled, m.window_mean.pooled, 1)}% lower than the plain average, a small gain.
      </p>
      <p className="caveat">
        It guesses one reading ahead{step ? `, which is ${step} s` : ''}. Lower is better. This error is measured in the model's compressed summary of the crowd, not in emotion percent. It was tested on {sequence.counts.test.clips} clips from {events} events it never trained on.
      </p>
      </div>
      <div className="b-chart">
      <ChartFrame head={['Method', 'Error (all test windows)', 'Error (average per clip)']} rows={[['Forecaster', m.lstm.pooled.toFixed(3), m.lstm.per_video.toFixed(3)], ['Plain average', m.window_mean.pooled.toFixed(3), m.window_mean.per_video.toFixed(3)], ['No change', m.repeat_last.pooled.toFixed(3), m.repeat_last.per_video.toFixed(3)]]} label="Forecast error">
        <BarRows rows={rows} max={Math.max(...rows.map((r) => r.value))} fmt={(v) => v.toFixed(3)} />
      </ChartFrame>
      </div>
      <Measured>
        <p>
          Data: {sequence.counts.test.windows} windows of {sequence.config.window} readings from {sequence.counts.test.clips} test clips, split by event so no event is in both training and test. File: results/sequence.json, made by <code>python {sequence.command.join(' ')}</code>.
        </p>
      </Measured>
    </div>
  );
}

function Crowds() {
  const [open, setOpen] = useState(null);
  if (!clips) {
    return (
      <div className="block">
        <h3>What does it say about real crowds?</h3>
        <Missing file="results/clips.json" />
      </div>
    );
  }
  const counts = clips.top_emotion_counts;
  const top = Object.keys(counts).reduce((a, b) => (counts[b] > counts[a] ? b : a));
  const picked = clips.clips.find((c) => c.id === open);
  const underHalf = clips.clips.filter((c) => Math.max(...c.mean_emotion_mix) < 0.5).length;
  return (
    <div className="block">
      <div className="b-head">
      <h3>What does it say about real crowds?</h3>
      <p className="answer">
        {top[0].toUpperCase() + top.slice(1)} is the top emotion in {counts[top]} of {clips.n_clips} clips, and many of them show parades and festivals. In {underHalf} of {clips.n_clips} clips the top emotion is under half of the mix.
        {!clips.rated_by_people && ' Nobody has rated these clips, so this shows a likely fault, not a score.'}
      </p>
      </div>
      <div className="b-chart">
      <ul className="legend">
        {ORDER.map((e) => (
          <li key={e}>
            <Swatch emotion={e} /> {e}
          </li>
        ))}
      </ul>
      <ChartFrame
        head={['Clip', ...ORDER, 'Top emotion']}
        rows={clips.clips.map((c) => [c.title, ...ORDER.map((e) => pct(c.mean_emotion_mix[clips.labels.indexOf(e)], 1)), c.top_emotion])}
        label="Emotion mix per clip"
      >
        <ul className="strips">
          {clips.clips.map((c) => (
            <li key={c.id}>
              <button type="button" aria-expanded={open === c.id} onClick={() => setOpen(open === c.id ? null : c.id)}>
                <span className="strip-name">{c.event}</span>
                <span className="strip" role="img" aria-label={ORDER.map((e) => `${e} ${pct(c.mean_emotion_mix[clips.labels.indexOf(e)])}`).join(', ')}>
                  {ORDER.map((e) => (
                    <span key={e} style={{ flexGrow: c.mean_emotion_mix[clips.labels.indexOf(e)], background: COLORS[e] }} />
                  ))}
                </span>
              </button>
              {open === c.id && (
                <div className="clip-info">
                  <p>
                    <strong>{picked.title}</strong>
                  </p>
                  <p>
                    By {picked.author}. Licence: {picked.licence}. Top emotion: {picked.top_emotion}. Faces read in {picked.frames_with_faces} of {picked.frames_analysed} frames.
                  </p>
                  <p>
                    <a href={picked.page_url} target="_blank" rel="noreferrer">
                      Source on Wikimedia Commons
                    </a>
                  </p>
                </div>
              )}
            </li>
          ))}
        </ul>
      </ChartFrame>
      </div>
      <Measured>
        <p>
          Data: {clips.n_clips} public-domain or openly licensed clips. {clips.note} File: results/clips.json, made by <code>python -m scripts.summarise_clips</code>.
        </p>
      </Measured>
    </div>
  );
}

export function Evidence({ samples = [] }) {
  return (
    <section id="how-good" aria-labelledby="good-title">
      <h2 id="good-title">How good is it?</h2>
      <p className="lead">Four questions, each answered with the measurements behind it.</p>
      <ClearFace />
      <SmallFaces samples={samples} />
      <Forecast samples={samples} />
      <Crowds />
    </section>
  );
}
