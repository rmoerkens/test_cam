/* Keep model inference off the UI thread. */
const TF = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.9.0/dist/tf.min.js';
const LITE = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const OPENCV = 'https://docs.opencv.org/4.12.0/opencv.js';
const SIZE = 1024;
const CANDIDATES = 87040;
const MAX_BOXES = 30;
const rgb = new Float32Array(SIZE * SIZE * 3);
let predict;
let channelFirst;
let tracker;

function decode(data, threshold, frame, coordinateScale) {
  const boxes = [];
  const { x, y, width, height } = frame;
  const clamp = value => Math.max(0, Math.min(1, value));
  for (let index = 0; index < CANDIDATES; index++) {
    const score = data[4 * CANDIDATES + index];
    if (!Number.isFinite(score) || score < threshold) continue;
    const cx = data[index] * coordinateScale;
    const cy = data[CANDIDATES + index] * coordinateScale;
    const halfWidth = data[2 * CANDIDATES + index] * coordinateScale / 2;
    const halfHeight = data[3 * CANDIDATES + index] * coordinateScale / 2;
    const left = clamp((cx - halfWidth - x) / width);
    const top = clamp((cy - halfHeight - y) / height);
    const right = clamp((cx + halfWidth - x) / width);
    const bottom = clamp((cy + halfHeight - y) / height);
    if (right > left && bottom > top) boxes.push({ left, top, right, bottom, score });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes.slice(0, 1000)) {
    if (kept.some(other => overlap(box, other) > 0.45)) continue;
    kept.push(box);
    if (kept.length === MAX_BOXES) break;
  }
  return kept;
}

function overlap(a, b) {
  const intersection =
    Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) *
    Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  const area = box => (box.right - box.left) * (box.bottom - box.top);
  return intersection / (area(a) + area(b) - intersection);
}

function checkOutput(shape) {
  if (shape?.join(',') !== `1,5,${CANDIDATES}`) {
    throw new Error('The model returned an unexpected detection format.');
  }
}

async function loadOriginal(bytes) {
  const signature = new Uint8Array(bytes, 4, 4);
  if (String.fromCharCode(...signature) !== 'TFL3') throw new Error('The original model file is invalid.');
  importScripts(TF, `${LITE}dist/tf-tflite.min.js`);
  tflite.setWasmPath(`${LITE}wasm/`);
  await tf.setBackend('cpu');
  const model = await tflite.loadTFLiteModel(bytes, { numThreads: 1 });
  if (model.inputs[0]?.shape.join(',') !== '1,1024,1024,3' || model.inputs[0].dtype !== 'float32') {
    throw new Error('Expected the 1024 × 1024 original Nezara detector.');
  }
  return () => tf.tidy(() => {
    const output = model.predict(tf.tensor4d(rgb, [1, SIZE, SIZE, 3]));
    checkOutput(output.shape);
    return output.dataSync();
  });
}

async function loadGreenhouse(bytes) {
  importScripts(`${ORT}ort.wasm.min.js`);
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const model = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  const input = new ort.Tensor('float32', rgb, [1, 3, SIZE, SIZE]);
  return async () => {
    const results = await model.run({ [model.inputNames[0]]: input });
    const output = results[model.outputNames[0]];
    checkOutput(output.dims);
    return output.data;
  };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      channelFirst = data.selected !== 'original';
      predict = await (channelFirst ? loadGreenhouse(data.model) : loadOriginal(data.model));
      if (data.selected === 'latest') {
        if (!self.NezaraTracker) importScripts('./temporal.js?v=3');
        importScripts(OPENCV);
        const cv = self.cv;
        // This build's runtime callback supplies the module itself, which is also a thenable.
        if (typeof cv?.then === 'function') await new Promise((ready, fail) => cv.then(() => ready(), fail));
        if (!cv?.calcOpticalFlowPyrLK) throw new Error('The tracking runtime could not load. Check your connection and reload.');
        tracker = new self.NezaraTracker.TemporalTracker(cv);
      }
      rgb.fill(114 / 255);
      await predict();
      self.postMessage({ type: 'ready' });
      return;
    }
    const start = performance.now();
    const area = SIZE * SIZE;
    for (let src = 0, pixel = 0; src < data.pixels.length; src += 4, pixel++) {
      const dest = channelFirst ? pixel : pixel * 3;
      const stride = channelFirst ? area : 1;
      rgb[dest] = data.pixels[src] / 255;
      rgb[dest + stride] = data.pixels[src + 1] / 255;
      rgb[dest + 2 * stride] = data.pixels[src + 2] / 255;
    }
    const threshold = tracker ? self.NezaraTracker.minimumConfidence : data.threshold;
    const raw = decode(await predict(), threshold, data.frame, channelFirst ? 1 : SIZE);
    const boxes = tracker ? tracker.track(data.pixels, SIZE, data.frame, raw, data.scan) : raw;
    self.postMessage({ type: 'boxes', boxes, ms: performance.now() - start, scan: data.scan });
  } catch (error) {
    self.postMessage({ type: 'error', message: error.message || String(error), scan: data.scan });
  }
};
