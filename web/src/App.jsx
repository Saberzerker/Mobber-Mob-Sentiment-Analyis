import React, { useState, useCallback } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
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

export default function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);

  const analyze = useCallback(async () => {
    if (!file) return;
    if (!API_URL) {
      setError('API URL not configured. Set VITE_API_URL environment variable.');
      return;
    }
    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await axios.post(`${API_URL}/analyze`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 300000,
      });
      setResult(res.data);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message;
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, [file]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const dropped = e.dataTransfer.files[0];
    if (dropped) setFile(dropped);
  }, []);

  const mobChartData =
    result?.frames?.map((f) => ({
      time: f.timestamp,
      'Mob Score': f.mob_score,
      'Trend': f.trend_score,
    })) || [];

  const emotionData =
    result?.frames?.map((f) => ({
      time: f.timestamp,
      ...EMOTIONS.reduce((acc, e) => {
        acc[e] = +(f.emotion_probs?.[e] || 0).toFixed(4);
        return acc;
      }, {}),
    })) || [];

  const downsampledEmotionData = emotionData.length > 200
    ? emotionData.filter((_, i) => i % Math.ceil(emotionData.length / 200) === 0 || i === emotionData.length - 1)
    : emotionData;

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
          onChange={(e) => setFile(e.target.files[0])}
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

      {error && <div className="error">{error}</div>}

      {loading && (
        <div className="loading">
          <div className="spinner" />
          <p>Processing video frames... This may take a few minutes.</p>
        </div>
      )}

      {result && (
        <div className="results">
          <div className="summary-cards">
            <div className="card">
              <h3>Peak Tension</h3>
              <span className="big-number">
                {result.summary.peak_mob_score?.toFixed(3)}
              </span>
              <p>
                at {result.summary.peak_timestamp}s —{' '}
                {result.summary.peak_emotion}
              </p>
            </div>
            <div className="card">
              <h3>Average Tension</h3>
              <span className="big-number">
                {result.summary.avg_mob_score?.toFixed(3)}
              </span>
              <p>across {result.summary.total_frames_analyzed} frames</p>
            </div>
            <div className="card">
              <h3>Trajectory</h3>
              <span className="big-number trajectory">
                {result.summary.trajectory_direction}
              </span>
              <p>crowd sentiment direction</p>
            </div>
          </div>

          <div className="chart-section">
            <h2>Mob Score Over Time</h2>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={mobChartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" label={{ value: 'Time (s)', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 1]} label={{ value: 'Mob Score', angle: -90, position: 'insideLeft' }} />
                <Tooltip />
                <Line type="monotone" dataKey="Mob Score" stroke="#e74c3c" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="Trend" stroke="#f39c12" strokeWidth={2} strokeDasharray="5 5" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="chart-section">
            <h2>Emotion Breakdown</h2>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={downsampledEmotionData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" />
                <YAxis />
                <Tooltip />
                <Legend />
                {EMOTIONS.map((e) => (
                  <Bar key={e} dataKey={e} stackId="a" fill={EMOTION_COLORS[e]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
            {emotionData.length > 200 && (
              <p className="chart-note">
                Showing {downsampledEmotionData.length} of {emotionData.length} frames (downsampled for performance)
              </p>
            )}
          </div>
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
