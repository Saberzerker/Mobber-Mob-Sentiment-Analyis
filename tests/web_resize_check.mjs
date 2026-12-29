// node tests/web_resize_check.mjs <folder with cases.json and cases.bin>
// Runs the page's resize and grey conversion on images OpenCV already resized; prints one JSON line per case.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const { resizeArea, resizeLinear, resizeFace, cropGray } = await import(
  pathToFileURL(path.resolve('web/src/analyse.js')).href
);
const dir = process.argv[2];
const cases = JSON.parse(fs.readFileSync(`${dir}/cases.json`));
const blob = fs.readFileSync(`${dir}/cases.bin`);
for (const c of cases) {
  const src = new Uint8Array(blob.buffer, blob.byteOffset + c.at, c.n_in);
  const want = new Uint8Array(blob.buffer, blob.byteOffset + c.at + c.n_in, c.n_out);
  let got;
  if (c.kind === 'face') got = resizeFace(src, c.sw, c.sh);
  else if (c.kind === 'frame') got = resizeArea(src, c.sw, c.sh, 3, c.dw, c.dh, 1 / c.fx, 1 / c.fx);
  else if (c.kind === 'gray') got = cropGray(src, c.sw, 0, 0, c.sw, c.sh);
  else got = (c.kind === 'area' ? resizeArea : resizeLinear)(src, c.sw, c.sh, c.cn, c.dw, c.dh);
  let differ = 0;
  want.forEach((v, i) => {
    if (v !== got[i]) differ++;
  });
  console.log(JSON.stringify({ name: c.name, differ, size: want.length }));
}
