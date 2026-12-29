import React, { useCallback, useEffect, useRef, useState } from 'react';
import { COLORS, LABELS, ORDER, medianFaceWidth, pct } from './mix';
import { smallFaces } from './results';
import { EmotionBars, Swatch } from './ui';
import { TABS, Timeline } from './Timeline';
import { Upload } from './Upload';

const SAMPLE_NOTE = {
  emotions: 'Each colour is one emotion. Its height is the average score for that emotion across all the faces, with bigger faces counting more.',
  tension: 'Tension is a fixed formula on the emotion mix, from 0 to about 0.62. Angry, fearful, surprised and excited happy faces all raise it, so a joyful crowd can score higher than a sad one. It measures energy more than danger. It is not learned separately. The dashed line is the average of recent readings.',
  change: "How far the group's emotion mix has moved from the opening seconds. 0 is the same mix, 1 is a completely different one. Camera cuts can move it too. The line starts once the opening seconds are measured.",
  affect: 'Pleasant and energetic come from the emotion mix by a fixed table, not from a separate model. Happy is pleasant and energetic, sad is unpleasant and calm. Values run from -1 to 1.',
};

function FaceSize({ faces, width }) {
  const px = Math.round(medianFaceWidth([{ faces }], width));
  const test = testedAt(px);
  return (
    <div className="face-size">
      <p>
        Faces here are about <strong>{px} pixels</strong> wide.
      </p>
      {test && (
        <p>
          {test.below
            ? `That is smaller than anything we tested (${TESTED[TESTED.length - 1]} pixels was the smallest).`
            : `${test.over ? 'That is wider than our largest test size. ' : ''}In our test, faces ${test.size} pixels wide were read correctly ${pct(test.accuracy, 1)} of the time.`}{' '}
          <a href="#small-faces">See the chart</a>
        </p>
      )}
      <p className="note">That test used still photos already cropped to one face, and measured face size a little differently, so real video will be harder.</p>
    </div>
  );
}

function FaceDetail({ face, group, onClose }) {
  const top = LABELS[face.probs.indexOf(Math.max(...face.probs))];
  return (
    <div className="face-detail">
      <div className="row-between">
        <h3>Selected face</h3>
        <button type="button" className="link-btn" onClick={onClose}>
          Close
        </button>
      </div>
      <p>
        Read as <strong>{top}</strong> ({pct(Math.max(...face.probs))}). Its six scores, beside the whole group:
      </p>
      <table>
        <thead>
          <tr>
            <th scope="col">Emotion</th>
            <th scope="col">This face</th>
            <th scope="col">Group</th>
          </tr>
        </thead>
        <tbody>
          {ORDER.map((e) => (
            <tr key={e}>
              <th scope="row">
                <Swatch emotion={e} /> {e}
              </th>
              <td>{pct(face.probs[LABELS.indexOf(e)])}</td>
              <td>{pct(group[e])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const TESTED = ['48', '32', '24', '16', '12'];

// What our small-face test says about faces of this width (px). Null when there is no test file.
function testedAt(width) {
  if (!smallFaces) return null;
  if (width < Number(TESTED[TESTED.length - 1])) return { below: true };
  const size = TESTED.find((s) => Number(s) <= width) || TESTED[TESTED.length - 1];
  const key = size === '48' ? 'clean' : `${size} px`;
  return { size, accuracy: smallFaces.conditions[key].accuracy, over: width > 48 };
}

function SampleSwitch({ samples, source, onPick }) {
  const active = samples.find((s) => s.id === source?.id);
  return (
    <div className="sample-switch">
      <div role="group" aria-label="Sample clip" className="segmented">
        {samples.map((s) => (
          <button type="button" key={s.id} aria-pressed={source?.id === s.id} onClick={() => onPick(s.id)}>
            {s.label}
          </button>
        ))}
      </div>
      <p className="note credit">
        {active ? (
          <>
            Sample: {active.title}, {active.author},{' '}
            <a href={active.licenceUrl} target="_blank" rel="noreferrer">{active.licence}</a>.{' '}
            <a href={active.page} target="_blank" rel="noreferrer">Source on Wikimedia Commons</a>. Cut to 15 seconds and re-encoded.
          </>
        ) : (
          'Pick a sample clip to see a saved analysis.'
        )}
      </p>
    </div>
  );
}

export function Demo({ source, sampleError, samples, onPick, onUpload, isSample, lastSample }) {
  const [tab, setTab] = useState('emotions');
  const [t, setT] = useState(0);
  const [dims, setDims] = useState({ w: 16, h: 9 });
  const [known, setKnown] = useState(false); // true once the video's real size is known
  const [videoFailed, setVideoFailed] = useState(false);
  const [pin, setPin] = useState(null);
  const videoRef = useRef(null);
  const result = source?.result;

  useEffect(() => {
    setT(0);
    setPin(null);
    setVideoFailed(false);
    setDims({ w: 16, h: 9 });
    setKnown(false);
  }, [source]);

  // Follow playback, pause and seeking by polling the video clock.
  useEffect(() => {
    if (!result) return undefined;
    let id;
    const tick = () => {
      const v = videoRef.current;
      if (v) setT(Math.floor(v.currentTime * 20) / 20);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [result, videoFailed]);

  const seek = useCallback((time) => {
    const v = videoRef.current;
    if (v) v.currentTime = time;
    setT(time);
  }, []);

  const frames = result?.frames || [];
  const summary = result?.summary;
  const hasFaces = summary?.frames_with_faces > 0;
  const cur = frames.findLast((f) => f.timestamp <= t);
  const maxAge = 1.5 / (summary?.sample_fps || 1);
  const current = cur && t - cur.timestamp <= maxAge ? cur : null;
  const shown = current ? current.faces : [];
  const pinned = pin && current && current.timestamp === pin.ts ? current.faces[pin.i] : null;
  useEffect(() => {
    if (pin && (!current || current.timestamp !== pin.ts)) setPin(null);
  }, [pin, current]);

  const select = (i) => {
    videoRef.current?.pause();
    setPin({ ts: current.timestamp, i });
  };
  const tabKey = (e) => {
    const k = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!k) return;
    e.preventDefault();
    const next = TABS[(TABS.findIndex((x) => x.id === tab) + k + TABS.length) % TABS.length].id;
    setTab(next);
    document.getElementById(`tab-${next}`)?.focus();
  };

  return (
    <section className="demo" aria-labelledby="demo-title">
      <h1 id="demo-title">How does this crowd feel?</h1>
      <p className="lead">Mobber finds the faces in a video, reads the expression on each one, and shows how the group's mood changes.</p>

      {samples.length > 0 && <SampleSwitch samples={samples} source={source} onPick={onPick} />}

      {!source && !sampleError && <p role="status">Loading the sample clip...</p>}
      {sampleError && <p className="error" role="alert">{sampleError}</p>}

      {source && (
        <div className="demo-grid">
          <div
            className="player"
            style={{ width: `min(100%, ${(70 * dims.w) / dims.h}vh)` }}
          >
            {!videoFailed && (
              <div className="video-wrap" style={{ aspectRatio: `${dims.w} / ${dims.h}` }}>
                <video
                  key={source.url}
                  ref={videoRef}
                  src={source.url}
                  controls
                  playsInline
                  onLoadedMetadata={(e) => {
                    setDims({ w: e.target.videoWidth || 16, h: e.target.videoHeight || 9 });
                    setKnown(!!e.target.videoWidth);
                    if (source.start) {
                      e.target.currentTime = source.start;
                      setT(source.start);
                    }
                  }}
                  onError={() => setVideoFailed(true)}
                />
                <div className="overlay">
                  {shown.map((face, i) => {
                    const [x, y, w, h] = face.box;
                    const top = LABELS[face.probs.indexOf(Math.max(...face.probs))];
                    return (
                      <button
                        type="button"
                        key={i}
                        className="face-box"
                        aria-pressed={pinned === face}
                        aria-label={`Face ${i + 1}: ${top} ${pct(Math.max(...face.probs))}. Show its scores`}
                        onClick={() => select(i)}
                        style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%`, borderColor: COLORS[top] }}
                      >
                        <span className="face-label">
                          {top} {pct(Math.max(...face.probs))}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            {videoFailed && (
              <p className="note">This browser cannot play this video format, so the video is not shown. The results are unaffected.</p>
            )}

            {hasFaces ? (
              <div className="timeline-block">
                <div className="tabs" role="tablist" aria-label="What the timeline shows" onKeyDown={tabKey}>
                  {TABS.map((x) => (
                    <button
                      type="button"
                      key={x.id}
                      id={`tab-${x.id}`}
                      role="tab"
                      aria-selected={tab === x.id}
                      aria-controls="timeline-panel"
                      tabIndex={tab === x.id ? 0 : -1}
                      onClick={() => setTab(x.id)}
                    >
                      {x.label}
                    </button>
                  ))}
                </div>
                <div id="timeline-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
                  <Timeline frames={frames} tab={tab} t={t} onSeek={seek} />
                  <p className="note">{SAMPLE_NOTE[tab]} Drag or click the chart to jump to that moment. The arrow keys work too.</p>
                </div>
              </div>
            ) : (
              <p className="note">
                No faces were found in the {summary.total_frames_analyzed} frames checked, so there are no readings to chart.
              </p>
            )}
          </div>

          <aside className="right-now" aria-live="off">
            <h2>Right now</h2>
            {hasFaces ? (
              current && current.n_faces > 0 ? (
                <>
                  <p className="note">
                    At {t.toFixed(1)} s, {current.n_faces} {current.n_faces === 1 ? 'face' : 'faces'} read. Click a box on the video to see one face.
                  </p>
                  <EmotionBars mix={current.emotion_probs} />
                  {known && <FaceSize faces={current.faces} width={dims.w} />}
                  {pinned && <FaceDetail face={pinned} group={current.emotion_probs} onClose={() => setPin(null)} />}
                </>
              ) : (
                <p className="note">No faces at {t.toFixed(1)} s.</p>
              )
            ) : (
              <p className="note">No faces found in this video.</p>
            )}
          </aside>
        </div>
      )}

      <Upload onResult={onUpload} onBackToSample={() => onPick(lastSample)} isSample={isSample} />
    </section>
  );
}
