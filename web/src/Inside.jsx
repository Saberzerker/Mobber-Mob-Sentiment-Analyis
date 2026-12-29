import React, { useState } from 'react';
import { pct } from './mix';
import { sequence, student, studentOnnx } from './results';

const ARROWS = {
  right: { w: 28, h: 20, line: [0, 10, 22, 10], head: '28,10 20,5 20,15' },
  left: { w: 28, h: 20, line: [28, 10, 6, 10], head: '0,10 8,5 8,15' },
  down: { w: 20, h: 28, line: [10, 0, 10, 22], head: '10,28 5,20 15,20' },
  up: { w: 20, h: 28, line: [10, 28, 10, 6], head: '10,0 5,8 15,8' },
};

function ArrowSvg({ dir, dashed, className }) {
  const a = ARROWS[dir];
  return (
    <svg className={className} viewBox={`0 0 ${a.w} ${a.h}`} width={a.w} height={a.h} aria-hidden="true">
      <line x1={a.line[0]} y1={a.line[1]} x2={a.line[2]} y2={a.line[3]} stroke="#16201d" strokeWidth="2" strokeDasharray={dashed ? '4 3' : undefined} />
      <polygon points={a.head} fill="#16201d" />
    </svg>
  );
}

// Wide screens use the first direction, phones the second.
function Arrow({ area, wide, narrow, dashed }) {
  return (
    <span className={`arrow a-${area}`} aria-hidden="true">
      <ArrowSvg dir={wide} dashed={dashed} className="wide-only" />
      <ArrowSvg dir={narrow} dashed={dashed} className="narrow-only" />
    </span>
  );
}

// Plain sentences and facts for each part. Every fact is read from a results file.
function parts(fps) {
  const onnx = studentOnnx;
  const seq = sequence;
  return {
    video: { name: 'Video', sub: 'your clip', text: `Mobber reads the video frame by frame and looks at ${fps} of them every second.` },
    finder: { name: 'Face finder', sub: 'YuNet', text: 'A small face detector, YuNet from OpenCV Zoo, draws a box around each face. It finds where faces are and nothing else. Faces are never identified.' },
    reader: {
      name: 'Face reader',
      sub: 'the student',
      text: 'The student model gives each face a score for six emotions.',
      facts: [
        onnx && `${onnx.parameters.toLocaleString('en-US')} parameters, ${onnx.size_mb.toFixed(1)} MB, about ${onnx.cpu_ms_per_face.toFixed(1)} ms per face on a CPU.`,
        `On FER2013 validation faces it is right ${pct(student.best_val.accuracy, 1)} of the time, the teacher ${pct(student.teacher_val.accuracy, 1)}.`,
      ],
    },
    average: { name: 'Weighted average', sub: 'faces to one mix', text: 'The scores of all faces in a frame are averaged into one mix. Bigger faces count more. That is a design choice, not a measured best.' },
    mood: { name: 'Group mood', sub: 'the emotion mix', text: 'One emotion mix for each moment. Tension, pleasant and energetic are fixed formulas on this mix, not separate models.' },
    timeline: { name: 'Timeline', sub: 'what you see', text: "The page draws the group mood second by second. The forecaster's guess is computed but not drawn on the timeline." },
    forecaster: {
      name: 'Forecaster',
      sub: 'VAE + LSTM',
      text: seq ? `Squeezes each mix into ${seq.config.latent_dim} numbers (the VAE), then the LSTM guesses the next moment from the last ${seq.config.window}. It runs, but the page does not draw its guess.` : 'Guesses the next moment from the last readings. It runs, but the page does not draw its guess.',
      facts: seq && [`Trained on ${seq.counts.train.clips} clips and tested on ${seq.counts.test.clips} clips from other events.`],
    },
    teacher: {
      name: 'Teacher',
      sub: 'ViT, training only',
      text: 'A bigger model, ViT-base. The student was trained to copy it. It is not used when a video is analyzed.',
      facts: [`On FER2013 validation faces it is right ${pct(student.teacher_val.accuracy, 1)} of the time.`],
    },
  };
}

export function Inside({ fps }) {
  const [open, setOpen] = useState('reader');
  const all = parts(fps);
  const node = (id) => (
    <button type="button" className={`node n-${id}`} aria-pressed={open === id} onClick={() => setOpen(id)} onFocus={() => setOpen(id)}>
      <strong>{all[id].name}</strong>
      <span>{all[id].sub}</span>
    </button>
  );
  const sel = all[open];
  return (
    <div className="inside">
      <h3>What's inside</h3>
      <p className="note">Click or focus a part to read what it does. The dashed link is used only when the face reader is trained.</p>
      <div className="flow">
        {node('video')}
        <Arrow area="1" wide="right" narrow="down" />
        {node('finder')}
        <Arrow area="2" wide="right" narrow="down" />
        {node('reader')}
        <Arrow area="3" wide="right" narrow="down" />
        {node('average')}
        <Arrow area="4" wide="right" narrow="down" />
        {node('mood')}
        <Arrow area="5" wide="right" narrow="down" />
        {node('timeline')}
        <Arrow area="t" wide="up" narrow="left" dashed />
        <Arrow area="f" wide="down" narrow="right" />
        {node('teacher')}
        {node('forecaster')}
      </div>
      <div className="inside-detail" aria-live="polite">
        <h4>{sel.name}</h4>
        <p>{sel.text}</p>
        {sel.facts?.filter(Boolean).map((f) => (
          <p key={f} className="note">
            {f}
          </p>
        ))}
      </div>
    </div>
  );
}
