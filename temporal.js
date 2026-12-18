/* The offline camera-motion tracker, using normalized detection coordinates. */
(() => {
  const START = 0.20;
  const CONTINUE = 0.15;
  const clamp = value => Math.max(0, Math.min(1, value));

  function matchQuality(a, b) {
    const aw = a.right - a.left;
    const ah = a.bottom - a.top;
    const bw = b.right - b.left;
    const bh = b.bottom - b.top;
    if (Math.min(aw, ah, bw, bh) <= 0 ||
        Math.max(aw / bw, bw / aw, ah / bh, bh / ah) > 2.4) return null;
    const dx = (a.left + a.right - b.left - b.right) / (2 * Math.max(aw, bw));
    const dy = (a.top + a.bottom - b.top - b.bottom) / (2 * Math.max(ah, bh));
    const distance = Math.hypot(dx, dy);
    const common = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) *
      Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
    const iou = common / (aw * ah + bw * bh - common);
    return iou < 0.18 && distance > 0.53 ? null : 2 * iou - distance;
  }

  function shiftBox(box, { dx, dy }) {
    return {
      left: clamp(box.left + dx), top: clamp(box.top + dy),
      right: clamp(box.right + dx), bottom: clamp(box.bottom + dy), score: box.score,
    };
  }

  function median(values) {
    values.sort((a, b) => a - b);
    const middle = Math.floor(values.length / 2);
    return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
  }

  function reliableShift(vectors, minimum, tolerance) {
    if (vectors.length < minimum) return null;
    const dx = median(vectors.map(vector => vector[0]));
    const dy = median(vectors.map(vector => vector[1]));
    const agreeing = vectors.filter(([x, y]) => Math.hypot(x - dx, y - dy) <= tolerance);
    if (agreeing.length < minimum || agreeing.length * 2 < vectors.length) return null;
    return [median(agreeing.map(vector => vector[0])), median(agreeing.map(vector => vector[1]))];
  }

  function addCorners(cv, points, image, limit, distance, left = 0, top = 0) {
    const corners = new cv.Mat();
    try {
      cv.goodFeaturesToTrack(image, corners, limit, 0.015, distance);
      const xy = corners.data32F;
      for (let index = 0; index < xy.length; index += 2) {
        points.push(xy[index] + left, xy[index + 1] + top);
      }
    } finally {
      corners.delete();
    }
  }

  function addLocalCorners(cv, points, image, box) {
    const cx = (box.left + box.right) * image.cols / 2;
    const cy = (box.top + box.bottom) * image.rows / 2;
    const rx = Math.max(13, (box.right - box.left) * image.cols);
    const ry = Math.max(13, (box.bottom - box.top) * image.rows);
    const left = Math.max(0, Math.floor(cx - rx));
    const top = Math.max(0, Math.floor(cy - ry));
    const width = Math.min(image.cols, Math.ceil(cx + rx)) - left;
    const height = Math.min(image.rows, Math.ceil(cy + ry)) - top;
    if (Math.min(width, height) < 7) return;
    const roi = image.roi(new cv.Rect(left, top, width, height));
    try {
      addCorners(cv, points, roi, 18, 4, left, top);
    } finally {
      roi.delete();
    }
  }

  function opticalShifts(cv, before, now, tracks) {
    const stationary = { dx: 0, dy: 0, local: false };
    const points = [];
    addCorners(cv, points, before, 90, 18);
    const globalEnd = points.length / 2;
    const ranges = tracks.map(({ box }) => {
      const start = points.length / 2;
      addLocalCorners(cv, points, before, box);
      return [start, points.length / 2];
    });
    if (!points.length) return tracks.map(() => stationary);

    const startPoints = cv.matFromArray(points.length / 2, 1, cv.CV_32FC2, points);
    const forward = new cv.Mat();
    const backward = new cv.Mat();
    const forwardStatus = new cv.Mat();
    const backwardStatus = new cv.Mat();
    const errors = new cv.Mat();
    try {
      const window = new cv.Size(23, 23);
      const criteria = new cv.TermCriteria(cv.TermCriteria_COUNT | cv.TermCriteria_EPS, 20, 0.02);
      cv.calcOpticalFlowPyrLK(before, now, startPoints, forward, forwardStatus, errors, window, 3, criteria);
      cv.calcOpticalFlowPyrLK(now, before, forward, backward, backwardStatus, errors, window, 3, criteria);
      const newPoints = forward.data32F;
      const oldPoints = backward.data32F;
      const valid = forwardStatus.data;
      const validBack = backwardStatus.data;
      function deltas(start, end) {
        const vectors = [];
        for (let index = start; index < end; index++) {
          const x = index * 2;
          const y = x + 1;
          if (valid[index] && validBack[index] &&
              Math.hypot(points[x] - oldPoints[x], points[y] - oldPoints[y]) < 1.5) {
            vectors.push([newPoints[x] - points[x], newPoints[y] - points[y]]);
          }
        }
        return vectors;
      }
      const global = reliableShift(deltas(0, globalEnd), 8, 6);
      return ranges.map(([start, end]) => {
        const local = reliableShift(deltas(start, end), 3, 4);
        const [dx, dy] = local || global || [0, 0];
        return { dx: dx / now.cols, dy: dy / now.rows, local: Boolean(local) };
      });
    } finally {
      for (const mat of [startPoints, forward, backward, forwardStatus, backwardStatus, errors]) mat.delete();
    }
  }

  function grayFrame(cv, rgba, size, frame) {
    const image = new cv.Mat(size, size, cv.CV_8UC4);
    const small = new cv.Mat();
    const gray = new cv.Mat();
    let roi;
    try {
      image.data.set(rgba);
      roi = image.roi(new cv.Rect(frame.x, frame.y, frame.width, frame.height));
      const scale = Math.min(1, 960 / Math.max(frame.width, frame.height));
      const dimensions = new cv.Size(Math.max(1, Math.round(frame.width * scale)),
        Math.max(1, Math.round(frame.height * scale)));
      cv.resize(roi, small, dimensions, 0, 0, cv.INTER_AREA);
      cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
      return gray;
    } catch (error) {
      gray.delete();
      throw error;
    } finally {
      roi?.delete();
      small.delete();
      image.delete();
    }
  }

  class TemporalTracker {
    constructor(cv) {
      this.cv = cv;
      this.tracks = [];
      this.previous = null;
      this.scan = null;
    }

    reset() {
      this.previous?.delete();
      this.previous = null;
      this.tracks = [];
    }

    track(rgba, size, frame, detections, scan) {
      if (scan !== this.scan) {
        this.reset();
        this.scan = scan;
      }
      const current = grayFrame(this.cv, rgba, size, frame);
      try {
        if (this.previous && (this.previous.cols !== current.cols || this.previous.rows !== current.rows)) this.reset();
        const motions = this.tracks.length ? opticalShifts(this.cv, this.previous, current, this.tracks) : [];
        const boxes = this.update(detections, motions);
        this.previous?.delete();
        this.previous = current;
        return boxes;
      } catch (error) {
        current.delete();
        throw error;
      }
    }

    update(detections, motions) {
      const predicted = this.tracks.map((track, index) => shiftBox(track.box, motions[index]));
      const edges = [];
      predicted.forEach((box, track) => {
        detections.forEach((detection, index) => {
          if (detection.score < CONTINUE) return;
          const quality = matchQuality(box, detection);
          if (quality !== null) edges.push({ quality, track, index });
        });
      });
      edges.sort((a, b) => b.quality - a.quality || a.track - b.track || a.index - b.index);
      const assigned = new Map();
      const used = new Set();
      for (const { track, index } of edges) {
        if (assigned.has(track) || used.has(index)) continue;
        assigned.set(track, index);
        used.add(index);
      }
      const visible = [];
      const remaining = [];
      this.tracks.forEach((track, index) => {
        const hit = assigned.has(index);
        const previousHit = track.hits.at(-1);
        track.hits = [...track.hits.slice(-2), hit];
        const confirmed = track.hits.filter(Boolean).length >= 2;
        if (hit) {
          track.box = detections[assigned.get(index)];
          if (confirmed) visible.push(track.box);
          remaining.push(track);
        } else if (previousHit) {
          const box = predicted[index];
          if (box.right <= box.left || box.bottom <= box.top) return;
          track.box = box;
          if (confirmed && motions[index].local) visible.push({ ...box, tracked: true });
          remaining.push(track);
        }
      });
      detections.forEach((box, index) => {
        if (!used.has(index) && box.score >= START) remaining.push({ box, hits: [true] });
      });
      this.tracks = remaining;
      return visible;
    }
  }

  self.NezaraTracker = { TemporalTracker, minimumConfidence: CONTINUE };
})();
