import React, { useCallback, useRef, useState } from 'react';
import { MAX_SECONDS, analyseVideo } from './analyse';

export function Upload({ onResult, onBackToSample, isSample }) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(null); // null when idle
  const [error, setError] = useState(null);
  const [note, setNote] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const abort = useRef(null);
  const running = progress !== null;

  const choose = useCallback((f) => {
    abort.current?.abort(); // forget the analysis of the previous file
    setFile(f || null);
    setError(null);
    setNote(null);
    setProgress(null);
  }, []);

  const analyse = async () => {
    if (!file) return;
    const mine = new AbortController();
    abort.current = mine;
    setError(null);
    setNote(null);
    setProgress({ phase: 'models' });
    try {
      const { result, info } = await analyseVideo(file, { signal: mine.signal, onProgress: setProgress });
      onResult(file, result);
      setNote(`Done in ${Math.round(info.seconds)} s on ${info.provider === 'webgpu' ? 'the graphics chip (WebGPU)' : 'the processor (WASM)'}.`);
    } catch (err) {
      if (err.name === 'AbortError') setNote('Cancelled.');
      else setError(err.message || "This video couldn't be analysed.");
    } finally {
      if (abort.current === mine) setProgress(null);
    }
  };

  return (
    <div
      className={`upload${dragOver ? ' drag-over' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]);
      }}
    >
      <h2>Use your own video</h2>
      <p className="note">
        Your video stays on this computer. It is read here in the browser, up to {MAX_SECONDS / 60} minutes long, and nothing is uploaded.
      </p>
      <div className="upload-row">
        <input type="file" accept="video/*" id="file-input" className="visually-hidden" disabled={running} onChange={(e) => choose(e.target.files[0])} />
        <label className="btn secondary" htmlFor="file-input" aria-disabled={running}>
          {file ? 'Choose another video' : 'Choose a video'}
        </label>
        <span className="file-name">{file ? file.name : 'or drop one here'}</span>
        {running ? (
          <button type="button" className="btn secondary" onClick={() => abort.current?.abort()}>
            Cancel
          </button>
        ) : (
          <button type="button" className="btn" onClick={analyse} disabled={!file}>
            Analyze video
          </button>
        )}
        {!isSample && !running && (
          <button
            type="button"
            className="link-btn"
            onClick={() => {
              choose(null);
              onBackToSample();
            }}
          >
            Back to the sample
          </button>
        )}
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {running && (
        <p role="status" className="note">
          {progress.phase === 'models'
            ? 'Loading the models (about 20 to 35 MB the first time)...'
            : `Reading frame ${progress.done} of ${progress.total}...`}
          {progress.phase === 'frames' && <progress value={progress.done} max={progress.total} style={{ marginLeft: 8 }} />}
        </p>
      )}
      {note && !running && (
        <p role="status" className="note">
          {note}
        </p>
      )}
    </div>
  );
}
