const elements = Object.fromEntries(
  ['video', 'preview', 'placeholder', 'telemetry', 'count', 'speed', 'recording',
    'model', 'camera', 'record', 'download', 'status', 'confidence', 'confidence-value']
    .map(id => [id, document.getElementById(id)]),
);
const { video, preview, model, camera, record, download, status, confidence } = elements;
const canvas = preview.getContext('2d', { alpha: false });
const SIZE = 1024;
const input = document.createElement('canvas');
input.width = input.height = SIZE;
const source = input.getContext('2d', { alpha: false, willReadFrequently: true });

let worker;
let loadingTimeout;
let ready = false;
let stream;
let starting = false;
let scan = 0;
let busy = false;
let frameRequest;
let nextDetection = 0;
let lastVideoTime = -1;
let boxes = [];
let boxDimensions = '';
let recorder;
let clipUrl;
const canRecord = typeof MediaRecorder !== 'undefined' && typeof preview.captureStream === 'function';

if (!canRecord) record.hidden = true;

function message(text) {
  status.textContent = text;
}

function updateButtons() {
  model.disabled = Boolean(stream) || starting || Boolean(loadingTimeout);
  camera.disabled = starting;
  camera.textContent = stream ? 'Stop camera' : 'Start camera';
  record.disabled = !ready || !stream || preview.hidden || recorder?.state === 'inactive';
  record.textContent = recorder ? 'Stop recording' : 'Record clip';
}

function resetBoxes() {
  boxes = [];
  boxDimensions = '';
  elements.count.textContent = 'Scanning…';
  elements.speed.textContent = '';
}

function failDetector(error) {
  clearTimeout(loadingTimeout);
  loadingTimeout = undefined;
  worker?.terminate();
  worker = undefined;
  ready = false;
  busy = false;
  stopCamera();
  message(error);
}

model.addEventListener('change', () => {
  const file = model.files[0];
  if (!file) return;
  model.value = '';
  loadModel(() => file.arrayBuffer());
});

async function defaultModel() {
  const response = await fetch('./yolov8n.tflite', { signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw new Error('The model could not be downloaded. Refresh and try again.');
  return response.arrayBuffer();
}

async function loadModel(readBytes) {
  ready = false;
  busy = false;
  worker?.terminate();
  message('Loading detector…');
  try {
    const detector = new Worker('./detector.js');
    worker = detector;
    loadingTimeout = setTimeout(() => failDetector('The detector timed out. Check your connection and choose the model again.'), 90000);
    updateButtons();
    detector.onerror = () => failDetector('The detector could not start. Check your connection and choose the model again.');
    detector.onmessage = ({ data }) => {
      if (data.type === 'ready') {
        clearTimeout(loadingTimeout);
        loadingTimeout = undefined;
        ready = true;
        updateButtons();
        message(stream ? 'Camera live. Move slowly and get close to the leaves.' : 'Detector ready. Start the camera.');
      } else if (data.type === 'error') {
        failDetector(data.message);
      } else {
        busy = false;
        if (data.scan !== scan || !stream) return;
        boxes = data.boxes;
        elements.count.textContent = `${boxes.length} ${boxes.length === 1 ? 'detection' : 'detections'}`;
        elements.speed.textContent = `${Math.round(data.ms)} ms`;
      }
    };
    const bytes = await readBytes();
    if (worker === detector) detector.postMessage({ type: 'load', model: bytes }, [bytes]);
  } catch (error) {
    failDetector(error.message || 'The model file could not be opened.');
  }
}

camera.addEventListener('click', async () => {
  if (stream) {
    stopCamera();
    message('Camera stopped.');
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    message('Open this page over HTTPS in Safari to use the camera.');
    return;
  }
  starting = true;
  updateButtons();
  message('Waiting for camera permission…');
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 1280 } },
      audio: false,
    });
    const track = stream.getVideoTracks()[0];
    track.addEventListener('ended', () => {
      if (stream?.getVideoTracks().includes(track)) {
        stopCamera();
        message('The camera was disconnected.');
      }
    });
    video.srcObject = stream;
    await video.play();
    resetBoxes();
    nextDetection = 0;
    lastVideoTime = -1;
    frameRequest = requestAnimationFrame(render);
    if (ready) {
      message('Camera live. Move slowly and get close to the leaves.');
    } else if (!loadingTimeout) {
      loadModel(defaultModel);
    } else {
      message('Loading detector…');
    }
  } catch (error) {
    stopCamera();
    message(error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow camera access in Safari and try again.'
      : 'The rear camera could not be opened.');
  } finally {
    starting = false;
    updateButtons();
  }
});

function stopCamera() {
  if (recorder?.state === 'recording') recorder.stop();
  scan++;
  cancelAnimationFrame(frameRequest);
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.srcObject = null;
  preview.hidden = true;
  elements.telemetry.hidden = true;
  elements.placeholder.hidden = false;
  updateButtons();
}

function fit(width, height, targetWidth, targetHeight) {
  const scale = Math.min(targetWidth / width, targetHeight / height);
  const fittedWidth = Math.round(width * scale);
  const fittedHeight = Math.round(height * scale);
  return {
    x: Math.floor((targetWidth - fittedWidth) / 2),
    y: Math.floor((targetHeight - fittedHeight) / 2),
    width: fittedWidth,
    height: fittedHeight,
  };
}

function render(now) {
  if (!stream) return;
  frameRequest = requestAnimationFrame(render);
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (!width || !height || video.readyState < 2) return;
  if (!recorder) {
    const scale = Math.min(1, 1280 / Math.max(width, height));
    const renderWidth = Math.round(width * scale);
    const renderHeight = Math.round(height * scale);
    if (preview.width !== renderWidth || preview.height !== renderHeight) {
      preview.width = renderWidth;
      preview.height = renderHeight;
    }
  }
  const frame = fit(width, height, preview.width, preview.height);
  canvas.fillStyle = '#0a110e';
  canvas.fillRect(0, 0, preview.width, preview.height);
  canvas.drawImage(video, frame.x, frame.y, frame.width, frame.height);
  const dimensions = `${width}x${height}`;
  if (boxDimensions !== dimensions) {
    resetBoxes();
    boxDimensions = dimensions;
    scan++;
  }
  drawBoxes(frame);
  if (preview.hidden) {
    preview.hidden = false;
    elements.placeholder.hidden = true;
    elements.telemetry.hidden = false;
    updateButtons();
  }
  if (ready && !busy && now >= nextDetection && lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    nextDetection = now + 100;
    detect(width, height);
  }
}

function detect(width, height) {
  const frame = fit(width, height, SIZE, SIZE);
  source.fillStyle = '#727272';
  source.fillRect(0, 0, SIZE, SIZE);
  source.drawImage(video, frame.x, frame.y, frame.width, frame.height);
  const pixels = source.getImageData(0, 0, SIZE, SIZE).data;
  busy = true;
  worker.postMessage({ type: 'detect', pixels, frame, threshold: confidence.value / 100, scan }, [pixels.buffer]);
}

function drawBoxes(frame) {
  const fontSize = Math.max(19, frame.width / 28);
  canvas.font = `600 ${fontSize}px system-ui`;
  canvas.textBaseline = 'middle';
  canvas.lineWidth = Math.max(2, fontSize / 9);
  for (const box of boxes) {
    const left = frame.x + box.left * frame.width;
    const top = frame.y + box.top * frame.height;
    const width = (box.right - box.left) * frame.width;
    const height = (box.bottom - box.top) * frame.height;
    const text = `Nezara ${Math.round(box.score * 100)}%`;
    const labelWidth = canvas.measureText(text).width + 12;
    const labelHeight = fontSize + 8;
    const labelLeft = Math.min(left, frame.x + frame.width - labelWidth);
    const labelTop = Math.max(frame.y, top - labelHeight);
    canvas.strokeStyle = '#c9ef9a';
    canvas.strokeRect(left, top, width, height);
    canvas.fillStyle = '#c9ef9a';
    canvas.fillRect(labelLeft, labelTop, labelWidth, labelHeight);
    canvas.fillStyle = '#142113';
    canvas.fillText(text, labelLeft + 6, labelTop + labelHeight / 2);
  }
}

confidence.addEventListener('input', () => {
  elements['confidence-value'].value = `${confidence.value}%`;
  scan++;
  boxes = [];
});

record.addEventListener('click', () => {
  if (recorder) {
    if (recorder.state === 'recording') recorder.stop();
    updateButtons();
    return;
  }
  let clipStream;
  try {
    clipStream = preview.captureStream(24);
    const mimeType = ['video/mp4', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type));
    const clip = new MediaRecorder(clipStream, mimeType ? { mimeType } : undefined);
    const chunks = [];
    clip.ondataavailable = ({ data }) => { if (data.size) chunks.push(data); };
    clip.onstop = () => {
      clipStream.getTracks().forEach(track => track.stop());
      recorder = undefined;
      elements.recording.hidden = true;
      updateButtons();
      if (!chunks.length) {
        message('No clip was captured. Try recording again.');
        return;
      }
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      const type = clip.mimeType || chunks[0].type;
      clipUrl = URL.createObjectURL(new Blob(chunks, { type }));
      download.href = clipUrl;
      download.download = `nezara-${new Date().toISOString().replaceAll(':', '-')}${type.includes('mp4') ? '.mp4' : '.webm'}`;
      download.hidden = false;
      message('Clip ready. Tap Save clip.');
    };
    clip.onerror = () => message('Recording failed on this device.');
    clip.start(1000);
    recorder = clip;
    elements.recording.hidden = false;
    updateButtons();
  } catch {
    clipStream?.getTracks().forEach(track => track.stop());
    message('This browser could not record the annotated preview.');
  }
});

window.addEventListener('pagehide', stopCamera);
updateButtons();
