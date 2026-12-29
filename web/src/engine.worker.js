// Runs the two ONNX models with onnxruntime-web, in a worker so the page stays responsive.
// Started only when someone analyses a video (analyse.js createEngine).
// The wasm file and the models are copied into the build by Vite, so nothing comes from a CDN.
import studentUrl from '../../models/student.onnx?url';
import yunetUrl from './models/yunet_free_size.onnx?url';
import wasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url';
import webgpuWasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm?url';

const HEADS = ['cls', 'obj', 'bbox'].flatMap((h) => [8, 16, 32].map((s) => `${h}_${s}`));

// bundle 'webgpu' holds both runtimes (one 29 MB wasm, the asyncify build that goes with it); bundle 'wasm' is the smaller CPU-only one (15 MB).
async function open(bundle, ep) {
  const ort = bundle === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm');
  ort.env.logLevel = 'error'; // its warnings about shape ops on the CPU are expected
  ort.env.wasm.numThreads = 1; // more threads need cross-origin isolation, which static hosts can't give
  ort.env.wasm.wasmPaths = { wasm: bundle === 'webgpu' ? webgpuWasmUrl : wasmUrl };
  const options = { executionProviders: [ep], graphOptimizationLevel: 'all', logSeverityLevel: 3 };
  // one after the other: the WebGPU runtime refuses two sessions being created at once
  const detector = await ort.InferenceSession.create(yunetUrl, options);
  const student = await ort.InferenceSession.create(studentUrl, options);
  const engine = {
    name: ep,
    async detect(data, height, width) {
      const out = await detector.run({ input: new ort.Tensor('float32', data, [1, 3, height, width]) });
      const heads = {};
      for (const k of HEADS) heads[k] = Float32Array.from(await out[k].getData());
      Object.values(out).forEach((t) => t.dispose());
      return heads;
    },
    async classify(data, n) {
      const out = await student.run({ input: new ort.Tensor('float32', data, [n, 3, 224, 224]) });
      const logits = Float32Array.from(await out.logits.getData());
      out.logits.dispose();
      return logits;
    },
    release() {
      detector.release();
      student.release();
    },
  };
  try {
    // One small run each, so a WebGPU that can't really run these models fails here and not mid-video.
    await engine.detect(new Float32Array(3 * 64 * 64), 64, 64);
    await engine.classify(new Float32Array(3 * 224 * 224), 1);
  } catch (err) {
    engine.release();
    throw err;
  }
  return engine;
}

async function create(provider) {
  if (provider !== 'wasm' && globalThis.navigator?.gpu) {
    try {
      return await open('webgpu', 'webgpu');
    } catch (err) {
      if (provider === 'webgpu') throw err;
      console.warn('WebGPU did not work, using WASM:', err);
      return open('webgpu', 'wasm'); // same bundle and wasm file: nothing more to download
    }
  }
  return open('wasm', 'wasm');
}

// Messages in: { id, op: 'create' | 'detect' | 'classify' | 'release', ... }. Out: { id, ... } or { id, error }.
let engine;
self.onmessage = async ({ data: m }) => {
  try {
    if (m.op === 'create') {
      engine = await create(m.provider);
      self.postMessage({ id: m.id, name: engine.name });
    } else if (m.op === 'detect') {
      const heads = await engine.detect(m.data, m.height, m.width);
      self.postMessage({ id: m.id, heads }, Object.values(heads).map((h) => h.buffer));
    } else if (m.op === 'classify') {
      const logits = await engine.classify(m.data, m.n);
      self.postMessage({ id: m.id, logits }, [logits.buffer]);
    } else if (m.op === 'release') {
      engine?.release();
      self.postMessage({ id: m.id });
    }
  } catch (err) {
    self.postMessage({ id: m.id, error: String(err?.message ?? err) });
  }
};
