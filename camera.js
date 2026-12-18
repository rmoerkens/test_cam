const elements = Object.fromEntries(
  ['video', 'preview', 'placeholder', 'telemetry', 'count', 'speed', 'recording',
    'detector-choice', 'camera', 'clip', 'playback', 'play', 'restart', 'clip-time',
    'seek', 'record', 'download', 'status', 'confidence', 'confidence-value',
    'tracking-settings', 'confidence-settings']
    .map(id => [id, document.getElementById(id)]),
);
const { video, preview, camera, clip, play, restart, seek, record, download, status, confidence } = elements;
const choice = elements['detector-choice'];
const modelFiles = {
  latest: './nezara-yolo26n-p2-greenhouse-all-confirmed.onnx',
  original: './yolov8n.tflite',
  greenhouse: './nezara-yolo26n-p2-greenhouse.onnx',
};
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
let videoUrl;
let modelRequest;
const canRecord = typeof MediaRecorder !== 'undefined' && typeof preview.captureStream === 'function';

if (!canRecord) record.hidden = true;

function message(text) {
  status.textContent = text;
}

function updateButtons() {
  const tracking = choice.value === 'latest';
  elements['tracking-settings'].hidden = !tracking;
  elements['confidence-settings'].hidden = tracking;
  choice.disabled = Boolean(recorder);
  camera.disabled = starting;
  clip.disabled = starting || Boolean(recorder);
  camera.textContent = stream ? 'Stop camera' : 'Start camera';
  play.disabled = !videoUrl || !ready;
  restart.disabled = seek.disabled = !videoUrl || !Number.isFinite(video.duration);
  play.textContent = video.paused || video.ended ? 'Play' : 'Pause';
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
  modelRequest?.abort();
  ready = false;
  busy = false;
  if (videoUrl) video.pause();
  resetBoxes();
  updateButtons();
  message(error);
}

choice.addEventListener('change', () => {
  if (videoUrl) video.pause();
  loadModel();
});

async function loadModel() {
  const selected = choice.value;
  const label = choice.selectedOptions[0].textContent;
  clearTimeout(loadingTimeout);
  modelRequest?.abort();
  const request = new AbortController();
  modelRequest = request;
  ready = false;
  busy = false;
  scan++;
  resetBoxes();
  lastVideoTime = -1;
  worker?.terminate();
  let detector;
  message(`Loading ${label}…`);
  try {
    detector = new Worker('./detector.js?v=3');
    worker = detector;
    loadingTimeout = setTimeout(() => failDetector('The detector timed out. Check your connection and choose the model again.'), 90000);
    updateButtons();
    detector.onerror = () => {
      if (worker === detector) failDetector('The detector could not start. Check your connection and choose the model again.');
    };
    detector.onmessage = ({ data }) => {
      if (worker !== detector) return;
      if (data.type === 'ready') {
        clearTimeout(loadingTimeout);
        loadingTimeout = undefined;
        ready = true;
        updateButtons();
        message(videoUrl ? (selected === 'latest' ? 'Play the video to confirm tracks across frames.'
          : `${label} ready. Play or seek to compare frames.`)
          : stream ? `${label} live. Move slowly past the plants.` : `${label} ready.`);
      } else if (data.type === 'error') {
        failDetector(data.message);
      } else {
        busy = false;
        if (data.scan !== scan || (!stream && !videoUrl)) return;
        boxes = data.boxes;
        elements.count.textContent = `${boxes.length} ${boxes.length === 1 ? 'detection' : 'detections'}`;
        elements.speed.textContent = `${Math.round(data.ms)} ms`;
      }
    };
    const response = await fetch(modelFiles[selected], { signal: request.signal });
    if (!response.ok) throw new Error('The model file could not be downloaded. Check the connection and reload.');
    const bytes = await response.arrayBuffer();
    if (worker === detector) detector.postMessage({ type: 'load', model: bytes, selected }, [bytes]);
  } catch (error) {
    if (modelRequest === request && !request.signal.aborted) {
      failDetector(error.message || 'The model file could not be opened.');
    }
  }
}

camera.addEventListener('click', async () => {
  if (stream) {
    stopSource();
    message('Camera stopped.');
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    message('Open this page over HTTPS in Safari to use the camera.');
    return;
  }
  stopSource();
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
        stopSource();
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
      loadModel();
    } else {
      message('Loading detector…');
    }
  } catch (error) {
    stopSource();
    message(error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow camera access in Safari and try again.'
      : 'The rear camera could not be opened.');
  } finally {
    starting = false;
    updateButtons();
  }
});

function stopSource() {
  if (recorder?.state === 'recording') recorder.stop();
  scan++;
  cancelAnimationFrame(frameRequest);
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.pause();
  video.srcObject = null;
  if (videoUrl) {
    const url = videoUrl;
    videoUrl = undefined;
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
  elements.playback.hidden = true;
  preview.hidden = true;
  elements.telemetry.hidden = true;
  elements.placeholder.hidden = false;
  updateButtons();
}

clip.addEventListener('change', () => {
  const file = clip.files[0];
  if (!file) return;
  clip.value = '';
  stopSource();
  resetBoxes();
  nextDetection = 0;
  lastVideoTime = -1;
  videoUrl = URL.createObjectURL(file);
  video.src = videoUrl;
  elements.playback.hidden = false;
  frameRequest = requestAnimationFrame(render);
  updatePlayback();
  if (!ready && !loadingTimeout) loadModel();
  else if (ready) message('Video opened. Play or seek to compare frames.');
});

function updatePlayback() {
  if (!videoUrl) return;
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  seek.max = duration;
  seek.value = video.currentTime;
  elements['clip-time'].value = `${video.currentTime.toFixed(1)} s / ${duration.toFixed(1)} s`;
  updateButtons();
}

for (const event of ['loadeddata', 'durationchange', 'timeupdate', 'play', 'pause', 'ended']) {
  video.addEventListener(event, updatePlayback);
}
video.addEventListener('error', () => {
  if (!videoUrl) return;
  stopSource();
  message('This video could not be opened. Try a video recorded with the iPhone Camera app.');
});
video.addEventListener('seeking', () => {
  if (!videoUrl) return;
  scan++;
  resetBoxes();
  lastVideoTime = -1;
});
seek.addEventListener('input', () => {
  video.pause();
  video.currentTime = Number(seek.value);
});
restart.addEventListener('click', () => {
  video.pause();
  video.currentTime = 0;
});
play.addEventListener('click', () => {
  if (video.paused || video.ended) {
    video.play().catch(() => message('Playback could not start. Try opening the video again.'));
  } else video.pause();
});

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
  if (!stream && !videoUrl) return;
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
  if (ready && !busy && !video.seeking && now >= nextDetection && lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    nextDetection = now + (choice.value === 'latest' ? 125 : 100);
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
    const text = box.tracked ? 'Nezara tracking' : `Nezara ${Math.round(box.score * 100)}%`;
    const labelWidth = canvas.measureText(text).width + 12;
    const labelHeight = fontSize + 8;
    const labelLeft = Math.min(left, frame.x + frame.width - labelWidth);
    const labelTop = Math.max(frame.y, top - labelHeight);
    const color = box.tracked ? '#9bd482' : '#c9ef9a';
    canvas.strokeStyle = color;
    canvas.strokeRect(left, top, width, height);
    canvas.fillStyle = color;
    canvas.fillRect(labelLeft, labelTop, labelWidth, labelHeight);
    canvas.fillStyle = '#142113';
    canvas.fillText(text, labelLeft + 6, labelTop + labelHeight / 2);
  }
}

confidence.addEventListener('input', () => {
  elements['confidence-value'].value = `${confidence.value}%`;
  scan++;
  resetBoxes();
  lastVideoTime = -1;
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

window.addEventListener('pagehide', stopSource);
updateButtons();
