import React, { useMemo, useState } from 'react';
import { COLORS, LABELS, ORDER, groupMix, pct, startFrame } from './mix';
import { EmotionBars, Swatch } from './ui';
import { Timeline } from './Timeline';
import { Inside } from './Inside';

const LABEL_COUNT = 6; // faces that get a printed label in step 3; the rest stay as plain boxes

const topOf = (face) => LABELS[face.probs.indexOf(Math.max(...face.probs))];

// Indices of the largest faces, largest first.
const largest = (frame) =>
  frame.faces
    .map((f, i) => [f.box[2] * f.box[3], i])
    .sort((a, b) => b[0] - a[0])
    .slice(0, LABEL_COUNT)
    .map((x) => x[1]);

function Frame({ frame, mode, biggest, src }) {
  return (
    <div className="video-wrap still">
      <video key={src} src={`${src}#t=${frame.timestamp}`} muted playsInline preload="auto" aria-label={`One frame of the sample clip, at ${frame.timestamp} seconds`} />
      <div className="overlay">
        {mode !== 'none' &&
          frame.faces.map((face, i) => {
            const [x, y, w, h] = face.box;
            const read = mode === 'labels';
            return (
              <div
                key={i}
                className={`face-box static${read ? '' : ' plain'}`}
                style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%`, borderColor: read ? COLORS[topOf(face)] : undefined }}
              >
                {read && biggest.includes(i) && <span className="badge">{biggest.indexOf(i) + 1}</span>}
              </div>
            );
          })}
      </div>
    </div>
  );
}

export function HowItWorks({ sample }) {
  const [step, setStep] = useState(0);
  const [equal, setEqual] = useState(false);
  const frame = useMemo(() => startFrame(sample.result), [sample]);
  const biggest = useMemo(() => largest(frame), [frame]);
  const mix = groupMix(frame.faces, equal);
  const area = groupMix(frame.faces, false);
  const moved = ORDER.reduce((a, e) => (Math.abs(mix[e] - area[e]) > Math.abs(mix[a] - area[a]) ? e : a), ORDER[0]);

  const steps = [
    { title: 'Take a frame', text: `Mobber looks at ${sample.result.summary.sample_fps} frames every second of video. This is one of them, at ${frame.timestamp.toFixed(1)} s.` },
    { title: 'Find the faces', text: `A face detector draws a box around every face it finds. In this frame it found ${frame.n_faces}.` },
    { title: 'Read each face', text: `The face reader gives each face a score for six emotions. Each box is coloured by its top emotion. The ${LABEL_COUNT} largest faces are numbered and listed here, to keep the picture readable.` },
    { title: 'Combine them', text: "The scores of all the faces are averaged into one group mix. Bigger faces count more, because they usually hold more detail. That's a design choice, not a measured best." },
    { title: 'Follow it over time', text: 'Every frame adds one more reading. The marked line is this frame, so the whole clip becomes a timeline.' },
  ];
  const mode = step === 0 ? 'none' : step === 1 ? 'boxes' : 'labels';

  return (
    <section id="how-it-works" aria-labelledby="how-title">
      <h2 id="how-title">How it works</h2>
      <p className="lead">One real frame from the sample clip you chose above, with the real numbers Mobber found for it.</p>
      <ol className="stepper" aria-label="Steps">
        {steps.map((s, i) => (
          <li key={s.title}>
            <button type="button" aria-current={step === i ? 'step' : undefined} onClick={() => setStep(i)}>
              <span className="step-no">{i + 1}</span> {s.title}
            </button>
          </li>
        ))}
      </ol>
      <div className="how-grid">
        <Frame frame={frame} mode={mode} biggest={biggest} src={sample.url} />
        <div className="how-text">
          <h3>
            {step + 1}. {steps[step].title}
          </h3>
          <p>{steps[step].text}</p>
          {step === 2 && (
            <ol className="face-list">
              {biggest.map((i, k) => (
                <li key={i}>
                  <span className="badge static-badge">{k + 1}</span> <Swatch emotion={topOf(frame.faces[i])} /> {topOf(frame.faces[i])}, {pct(Math.max(...frame.faces[i].probs))}
                </li>
              ))}
            </ol>
          )}
          {step === 3 && (
            <>
              <label className="switch">
                <input type="checkbox" checked={equal} onChange={(e) => setEqual(e.target.checked)} />
                Count every face equally
              </label>
              {equal ? (
                <div className="side-by-side">
                  <div>
                    <h4>Bigger faces count more</h4>
                    <EmotionBars mix={area} />
                  </div>
                  <div>
                    <h4>Every face equal</h4>
                    <EmotionBars mix={mix} />
                  </div>
                </div>
              ) : (
                <EmotionBars mix={mix} />
              )}
              <p className="note" aria-live="polite">
                {equal
                  ? `Counting every face equally moves ${moved} from ${pct(area[moved])} to ${pct(mix[moved])}.`
                  : 'This is the mix saved for this frame in the sample result.'}
              </p>
            </>
          )}
          {step === 4 && <p className="note">The timeline below is the same one as in the demo, with this frame marked.</p>}
          <div className="step-nav">
            <button type="button" className="btn secondary" onClick={() => setStep(step - 1)} disabled={step === 0}>
              Back
            </button>
            <button type="button" className="btn" onClick={() => setStep(step + 1)} disabled={step === steps.length - 1}>
              Next
            </button>
          </div>
        </div>
      </div>
      {step === 4 && <Timeline frames={sample.result.frames} tab="emotions" t={frame.timestamp} />}
      <Inside fps={sample.result.summary.sample_fps} />
    </section>
  );
}
