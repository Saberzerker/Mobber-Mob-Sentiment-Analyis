import React, { useCallback, useRef, useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL || '';
const UNREACHABLE = "Can't reach the analysis server. Start it with: python -m app.main";

// A server answer with its own detail text (400, 413, 500) is shown as is; anything else means no server.
async function failureMessage(res) {
  try {
    const { detail } = await res.json();
    if (typeof detail === 'string' && detail) return detail;
  } catch {
    /* body was not JSON */
  }
  return res.status >= 500 ? UNREACHABLE : `The server could not analyze this video (status ${res.status}).`;
}

export function Upload({ onResult, onBackToSample, isSample }) {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const run = useRef(0);

  const choose = useCallback((f) => {
    run.current += 1; // ignore any analysis still in flight for the previous file
    setFile(f || null);
    setError(null);
    setLoading(false);
  }, []);

  const analyze = async () => {
    if (!file) return;
    const mine = ++run.current;
    setLoading(true);
    setError(null);
    const body = new FormData();
    body.append('file', file);
    try {
      const res = await fetch(`${API_URL}/analyze`, { method: 'POST', body });
      if (!res.ok) throw new Error(await failureMessage(res));
      const result = await res.json();
      if (mine === run.current) onResult(file, result);
    } catch (err) {
      if (mine === run.current) setError(err instanceof TypeError ? UNREACHABLE : err.message);
    } finally {
      if (mine === run.current) setLoading(false);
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
      <p className="note">This needs the analysis server. The sample above keeps working without it.</p>
      <div className="upload-row">
        <input type="file" accept="video/*" id="file-input" className="visually-hidden" onChange={(e) => choose(e.target.files[0])} />
        <label className="btn secondary" htmlFor="file-input">
          {file ? 'Choose another video' : 'Choose a video'}
        </label>
        <span className="file-name">{file ? file.name : 'or drop one here'}</span>
        <button type="button" className="btn" onClick={analyze} disabled={!file || loading}>
          {loading ? 'Analyzing...' : 'Analyze video'}
        </button>
        {!isSample && (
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
      {loading && (
        <p role="status" className="note">
          Reading the video. This can take a few minutes for long clips.
        </p>
      )}
    </div>
  );
}
