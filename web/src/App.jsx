import React, { useState, useCallback, useEffect, useRef } from 'react';
import {
  LineChart,
  Line,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from 'recharts';
import axios from 'axios';

const API_URL = import.meta.env.VITE_API_URL || '';
if (!API_URL && import.meta.env.PROD) {
  console.error('VITE_API_URL is not set. API calls will fail in production.');
}

const EMOTION_COLORS = {
  angry: '#e74c3c',
  fearful: '#8e44ad',
  happy: '#2ecc71',
  neutral: '#95a5a6',
  sad: '#3498db',
  surprised: '#f39c12',
};

const EMOTIONS = Object.keys(EMOTION_COLORS);

const fmt = (v) => (v == null ? 'n/a' : (+v).toFixed(3));

function TimeChart({ title, data, t, domain, area, note, children }) {
  const Chart = area ? AreaChart : LineChart;
  return (
    <div className="chart-section">
      <h2>{title}</h2>
      <ResponsiveContainer width="100%" height={300}>
        <Chart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="time"
            type="number"
            domain={[0, 'dataMax']}
            label={{ value: 'Time (s)', position: 'insideBottom', offset: -5 }}
          />
          <YAxis domain={domain} allowDataOverflow />
          <Tooltip formatter={fmt} />
          <Legend />
          {children}
          <ReferenceLine x={t} stroke="#fff" strokeDasharray="3 3" />
        </Chart>
      </ResponsiveContainer>
      {note && <p className="chart-note">{note}</p>}
    </div>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [videoUrl, setVideoUrl] = useState(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const [dims, setDims] = useState({ w: 16, h: 9 });
  const [t, setT] = useState(0);
  const videoRef = useRef(null);
  const run = useRef(0);

  const choose = useCallback((f) => {
    run.current += 1; // ignore any analysis still in flight for the previous file
    setFile(f || null);
    setResult(null);
    setError(null);
    setLoading(false);
    setVideoFailed(false);
    setDims({ w: 16, h: 9 });
    setT(0);
  }, []);

  useEffect(() => {
    if (!file) {
      setVideoUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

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

  const analyze = useCallback(async () => {
    if (!file) return;
    const mine = ++run.current;
    setLoading(true);
    setError(null);
    setResult(null);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await axios.post(`${API_URL}/analyze`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 3600000,
      });
      if (mine === run.current) setResult(res.data);
    } catch (err) {
      if (mine === run.current) setError(err.response?.data?.detail || err.message);
    } finally {
      if (mine === run.current) setLoading(false);
    }
  }, [file]);

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragOver(false);
      const dropped = e.dataTransfer.files[0];
      if (dropped) choose(dropped);
    },
    [choose]
  );

  const frames = result?.frames || [];
  const summary = result?.summary;
  const hasFaces = summary?.frames_with_faces > 0;

  const tensionData = frames.map((f) => ({
    time: f.timestamp,
    'Mob Score': f.mob_score ?? null,
    Trend: f.trend_score ?? null,
  }));
  const emotionData = frames.map((f) => ({
    time: f.timestamp,
    ...Object.fromEntries(EMOTIONS.map((e) => [e, f.emotion_probs?.[e] ?? null])),
  }));
  const driftData = frames.map((f) => ({ time: f.timestamp, Drift: f.drift ?? null }));
  const affectData = frames.map((f) => ({
    time: f.timestamp,
    Valence: f.valence ?? null,
    Arousal: f.arousal ?? null,
  }));

  const cur = frames.findLast((f) => f.timestamp <= t);
  const maxAge = 1.5 / (summary?.sample_fps || 1);
  const shown = cur && t - cur.timestamp <= maxAge ? cur.faces : [];

  return (
    <div className="app">
      <header>
        <h1>Mobber</h1>
        <p>Crowd Emotion &amp; Tension Trajectory Analyzer</p>
      </header>

      <div
        className={`drop-zone ${dragOver ? 'drag-over' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <input
          type="file"
          accept="video/*"
          onChange={(e) => choose(e.target.files[0])}
          id="file-input"
        />
        <label htmlFor="file-input">
          {file ? file.name : 'Drop a video here or click to browse'}
        </label>
      </div>

      <button
        className="analyze-btn"
        onClick={analyze}
        disabled={!file || loading}
      >
        {loading ? 'Analyzing...' : 'Analyze Video'}
      </button>

      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}

      {loading && (
        <div className="loading" role="status">
          <div className="spinner" aria-hidden="true" />
          <p>Processing video frames... This may take several minutes for long clips.</p>
        </div>
      )}

      {result && (
        <div className="results">
          {videoUrl && !videoFailed && (
            <div
              className="video-wrap"
              style={{
                aspectRatio: `${dims.w} / ${dims.h}`,
                width: `min(100%, ${(70 * dims.w) / dims.h}vh)`,
              }}
            >
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                onLoadedMetadata={(e) =>
                  setDims({ w: e.target.videoWidth || 16, h: e.target.videoHeight || 9 })
                }
                onError={() => setVideoFailed(true)}
              />
              <div className="overlay" aria-hidden="true">
                {shown.map((face, i) => {
                  const [x, y, w, h] = face.box;
                  return (
                    <div
                      key={i}
                      className="face-box"
                      style={{
                        left: `${x * 100}%`,
                        top: `${y * 100}%`,
                        width: `${w * 100}%`,
                        height: `${h * 100}%`,
                        borderColor: EMOTION_COLORS[face.emotion] || '#fff',
                      }}
                    >
                      <span className="face-label">
                        {face.emotion} {Math.round(face.confidence * 100)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          {videoFailed && (
            <p className="chart-note">
              This browser cannot play this video format, so the video is not shown. The results below are unaffected.
            </p>
          )}

          {!hasFaces ? (
            <div className="card">
              <h3>No faces found</h3>
              <p>
                No faces were detected in the {summary.total_frames_analyzed} frames analyzed, so there are no scores or charts.
              </p>
            </div>
          ) : (
            <>
              <div className="summary-cards">
                <div className="card">
                  <h3>Peak Tension</h3>
                  <span className="big-number">{fmt(summary.peak_mob_score)}</span>
                  <p>
                    at {summary.peak_timestamp ?? 'n/a'}s — {summary.peak_emotion ?? 'n/a'}
                  </p>
                </div>
                <div className="card">
                  <h3>Average Tension</h3>
                  <span className="big-number">{fmt(summary.avg_mob_score)}</span>
                  <p>
                    {summary.frames_with_faces} of {summary.total_frames_analyzed} frames had faces
                  </p>
                </div>
                <div className="card">
                  <h3>Trajectory</h3>
                  <span className="big-number trajectory">
                    {summary.trajectory_direction ?? 'n/a'}
                  </span>
                  <p>crowd sentiment direction</p>
                </div>
                <div className="card">
                  <h3>Max Drift</h3>
                  <span className="big-number">{fmt(summary.max_drift)}</span>
                  <p>final drift {fmt(summary.final_drift)}</p>
                </div>
              </div>

              <TimeChart
                title="Tension Over Time"
                data={tensionData}
                t={t}
                domain={[0, 0.7]}
              >
                <Line type="monotone" dataKey="Mob Score" stroke="#e74c3c" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="Trend" stroke="#f39c12" strokeWidth={2} strokeDasharray="5 5" dot={false} isAnimationActive={false} />
              </TimeChart>

              <TimeChart title="Emotion Mix" data={emotionData} t={t} domain={[0, 1]} area>
                {EMOTIONS.map((e) => (
                  <Area key={e} type="monotone" dataKey={e} stackId="a" stroke={EMOTION_COLORS[e]} fill={EMOTION_COLORS[e]} isAnimationActive={false} />
                ))}
              </TimeChart>

              <TimeChart
                title="Crowd Drift"
                data={driftData}
                t={t}
                domain={[0, 1]}
                note="Shows how far the crowd's emotion mix has moved from the clip's opening seconds (0 = the same, 1 = completely different); camera cuts can also move it."
              >
                <Line type="monotone" dataKey="Drift" stroke="#667eea" strokeWidth={2} dot={false} isAnimationActive={false} />
              </TimeChart>

              <TimeChart title="Valence and Arousal" data={affectData} t={t} domain={[-1, 1]}>
                <Line type="monotone" dataKey="Valence" stroke="#2ecc71" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="Arousal" stroke="#e67e22" strokeWidth={2} strokeDasharray="5 5" dot={false} isAnimationActive={false} />
              </TimeChart>
            </>
          )}
        </div>
      )}

      <footer>
        <p>
          Mobber — Knowledge-distilled crowd emotion analysis with VAE + LSTM
          trajectory prediction
        </p>
      </footer>
    </div>
  );
}
