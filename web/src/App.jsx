import React, { useCallback, useEffect, useState } from 'react';
import { Demo } from './Demo';
import { HowItWorks } from './HowItWorks';
import { Evidence } from './Evidence';
import { Limits } from './Limits';
import { SAMPLES } from './samples';
import { startFrame } from './mix';

const BASE = import.meta.env.BASE_URL;
const load = (s) =>
  fetch(`${BASE}${s.file}.json`)
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error(String(res.status)))))
    .then((result) => ({ ...s, name: `${s.file}.webm`, url: `${BASE}${s.file}.webm`, result, start: startFrame(result)?.timestamp ?? 0, isSample: true }));

export default function App() {
  const [samples, setSamples] = useState({}); // id -> loaded sample
  const [sampleError, setSampleError] = useState(null);
  const [source, setSource] = useState(null);
  const [lastSample, setLastSample] = useState(SAMPLES[0].id);

  useEffect(() => {
    let live = true;
    Promise.all(SAMPLES.map(load))
      .then((all) => {
        if (!live) return;
        setSamples(Object.fromEntries(all.map((s) => [s.id, s])));
        setSource(all[0]);
      })
      .catch(() => live && setSampleError('The sample results could not be loaded. You can still analyze your own video below.'));
    return () => {
      live = false;
    };
  }, []);

  // An uploaded video plays from a blob URL that is released when it is replaced.
  useEffect(() => {
    const url = source?.url;
    return () => {
      if (url?.startsWith('blob:')) URL.revokeObjectURL(url);
    };
  }, [source]);

  const pick = useCallback(
    (id) => {
      setLastSample(id);
      setSource(samples[id]);
    },
    [samples],
  );
  const onUpload = useCallback((file, result) => setSource({ name: file.name, url: URL.createObjectURL(file), result }), []);
  const loaded = SAMPLES.map((s) => samples[s.id]).filter(Boolean);
  const how = samples[lastSample];

  return (
    <>
      <div className="demo-note" role="note">
        <strong>Research demo.</strong> These readings aren't reliable on real crowds yet.{' '}
        <a href="#how-good">See how good it is</a>
      </div>
      <header className="site-header">
        <span className="brand">Mobber</span>
        <nav aria-label="Sections">
          <a href="#how-it-works">How it works</a>
          <a href="#how-good">How good is it?</a>
          <a href="#limits">What it can't do yet</a>
        </nav>
      </header>
      <main>
        <Demo
          source={source}
          sampleError={sampleError}
          samples={loaded}
          onPick={pick}
          onUpload={onUpload}
          isSample={!source || source.isSample}
          lastSample={lastSample}
        />
        {how && <HowItWorks sample={how} />}
        <Evidence samples={loaded} />
        <Limits />
      </main>
      <footer>
        <p>Mobber: group emotion from video. Faces are never identified.</p>
      </footer>
    </>
  );
}
