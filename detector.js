/* A classic worker runs LiteRT inference without blocking the camera preview. */
const TF = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.9.0/dist/tf.min.js';
const LITE = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/';
const SIZE = 1024;
const CANDIDATES = 87040;
const MAX_BOXES = 30;
const rgb = new Float32Array(SIZE * SIZE * 3);
let model;

function decode(data, threshold, frame) {
  const boxes = [];
  const { x, y, width, height } = frame;
  const clamp = value => Math.max(0, Math.min(1, value));
  for (let index = 0; index < CANDIDATES; index++) {
    const score = data[4 * CANDIDATES + index];
    if (!Number.isFinite(score) || score < threshold) continue;
    const cx = data[index] * SIZE;
    const cy = data[CANDIDATES + index] * SIZE;
    const halfWidth = data[2 * CANDIDATES + index] * SIZE / 2;
    const halfHeight = data[3 * CANDIDATES + index] * SIZE / 2;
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

function predict() {
  return tf.tidy(() => {
    const input = tf.tensor4d(rgb, [1, SIZE, SIZE, 3]);
    const output = model.predict(input);
    if (!output.shape || output.shape.join(',') !== `1,5,${CANDIDATES}`) {
      throw new Error('Expected the single-class Kin yolov8n.tflite detector.');
    }
    return output.dataSync();
  });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      const signature = new Uint8Array(data.model, 4, 4);
      if (String.fromCharCode(...signature) !== 'TFL3') throw new Error('Choose a TensorFlow Lite model.');
      importScripts(TF, `${LITE}dist/tf-tflite.min.js`);
      tflite.setWasmPath(`${LITE}wasm/`);
      await tf.setBackend('cpu');
      model = await tflite.loadTFLiteModel(data.model, { numThreads: 1 });
      if (model.inputs[0]?.shape.join(',') !== '1,1024,1024,3' || model.inputs[0].dtype !== 'float32') {
        throw new Error('Expected the 1024 × 1024 Kin yolov8n.tflite detector.');
      }
      rgb.fill(114 / 255);
      predict();
      self.postMessage({ type: 'ready' });
      return;
    }
    const start = performance.now();
    for (let src = 0, dest = 0; src < data.pixels.length; src += 4) {
      rgb[dest++] = data.pixels[src] / 255;
      rgb[dest++] = data.pixels[src + 1] / 255;
      rgb[dest++] = data.pixels[src + 2] / 255;
    }
    const boxes = decode(predict(), data.threshold, data.frame);
    self.postMessage({ type: 'boxes', boxes, ms: performance.now() - start, scan: data.scan });
  } catch (error) {
    self.postMessage({ type: 'error', message: error.message || String(error), scan: data.scan });
  }
};
