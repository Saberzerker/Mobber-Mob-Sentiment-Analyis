import React from 'react';
import { clips } from './results';
import { SAMPLES } from './samples';

export function Limits() {
  return (
    <section id="limits" aria-labelledby="limits-title">
      <h2 id="limits-title">What it can't do yet</h2>
      <ul className="limits">
        <li>
          <strong>Small or blurred faces.</strong> Crowd faces are often tiny, and the readings get much worse as faces shrink. The face finder also misses faces, and sometimes boxes something that isn't one.
        </li>
        <li>
          <strong>No human ratings of crowds.</strong> Nobody has said what these crowds really felt, so we can't give a crowd accuracy yet.
        </li>
        <li>
          <strong>Expressions are not feelings.</strong> A face can look sad or neutral without the person feeling that way.
        </li>
        <li>
          <strong>Faces only.</strong> Sound, body language and the scene are ignored.
        </li>
      </ul>
      <h3>Sources and licences</h3>
      <ul className="sources">
        {SAMPLES.map((x) => (
          <li key={x.id}>
            Sample clip ({x.label.toLowerCase()}): {x.title}, {x.author},{' '}
            <a href={x.licenceUrl} target="_blank" rel="noreferrer">
              {x.licence}
            </a>
            , from{' '}
            <a href={x.page} target="_blank" rel="noreferrer">
              Wikimedia Commons
            </a>
            . Cut to 15 seconds and re-encoded.
          </li>
        ))}
        <li>Emotion training faces: FER2013. Face finder: YuNet from OpenCV Zoo (MIT licence).</li>
        {clips && <li>The {clips.n_clips} crowd clips are public-domain or openly licensed. Open a clip above to see its author, licence and link.</li>}
        <li>Font: Schibsted Grotesk, SIL Open Font Licence.</li>
      </ul>
    </section>
  );
}
