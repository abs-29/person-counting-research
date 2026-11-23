/** Decode YOLO11 person boxes. Models may have one class or 80 COCO classes. */
export function letterbox(width, height, size = 640) {
  if (!(width > 0 && height > 0)) throw new Error('Invalid image dimensions');
  const ratio = Math.min(size / width, size / height);
  const resizedWidth = Math.max(1, Math.round(width * ratio));
  const resizedHeight = Math.max(1, Math.round(height * ratio));
  const tensorWidth = Math.ceil(resizedWidth / 32) * 32;
  const tensorHeight = Math.ceil(resizedHeight / 32) * 32;
  return { ratio, resizedWidth, resizedHeight, padX: Math.floor((tensorWidth - resizedWidth) / 2), padY: Math.floor((tensorHeight - resizedHeight) / 2), tensorWidth, tensorHeight, size };
}

export function intersectionOverUnion(a, b) {
  const intersection = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
  return union > 0 ? intersection / union : 0;
}

export function nms(candidates, iouThreshold = 0.7, maximum = 300) {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence || a.index - b.index);
  const kept = [];
  for (const candidate of sorted) {
    if (kept.every(box => intersectionOverUnion(box, candidate) <= iouThreshold)) kept.push(candidate);
    if (kept.length >= maximum) break;
  }
  return kept;
}

export function decodePersonOutput(data, dimensions, transform, originalWidth, originalHeight, confidence = 0.25, iou = 0.7) {
  if (dimensions.length !== 3 || dimensions[0] !== 1 || ![5, 84].includes(dimensions[1])) throw new Error('Expected YOLO11 output [1,5,N] or [1,84,N].');
  if (!(confidence > 0 && confidence < 1) || !(iou > 0 && iou <= 1)) throw new Error('Invalid frozen inference policy.');
  const count = dimensions[2];
  if (!Number.isInteger(count) || count < 1 || data.length !== dimensions[1] * count) throw new Error('Malformed model output.');
  const candidates = [];
  for (let i = 0; i < count; i++) {
    const score = data[4 * count + i];
    // Ultralytics inference uses a strict > comparison at the score boundary.
    if (!Number.isFinite(score) || score <= confidence) continue;
    // Ultralytics first takes each candidate's highest class score, then
    // keeps only class 0 (person). A confident car must not become a person.
    let isPerson = true;
    for (let channel = 5; channel < dimensions[1]; channel++) {
      if (data[channel * count + i] > score) { isPerson = false; break; }
    }
    if (!isPerson) continue;
    const cx = data[i], cy = data[count + i], w = data[2 * count + i], h = data[3 * count + i];
    if (![cx, cy, w, h].every(Number.isFinite) || w <= 0 || h <= 0) continue;
    candidates.push({ index: i, confidence: score, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
  }
  // Apply NMS before scaling/clipping, as in the original inference pipeline.
  const clamp = (value, max) => Math.min(max, Math.max(0, value));
  return nms(candidates, iou).map(box => ({
    confidence: box.confidence,
    x1: clamp((box.x1 - transform.padX) / transform.ratio, originalWidth),
    y1: clamp((box.y1 - transform.padY) / transform.ratio, originalHeight),
    x2: clamp((box.x2 - transform.padX) / transform.ratio, originalWidth),
    y2: clamp((box.y2 - transform.padY) / transform.ratio, originalHeight),
  })).filter(box => box.x2 > box.x1 && box.y2 > box.y1);
}

export function rgbaToCHW(rgba, width, height = width) {
  const area = width * height;
  if (rgba.length !== area * 4) throw new Error('Unexpected image buffer size');
  const output = new Float32Array(area * 3);
  for (let i = 0; i < area; i++) {
    output[i] = rgba[i * 4] / 255;
    output[area + i] = rgba[i * 4 + 1] / 255;
    output[area * 2 + i] = rgba[i * 4 + 2] / 255;
  }
  return output;
}

/** Fixed multi-scale policy measured on the full validation set. */
export function mergeDetailDetections(base, detail, width, height, policy) {
  const kept=base.filter(box=>policy.consensus_floor==null || box.confidence>=policy.consensus_floor || detail.some(d=>d.confidence>=policy.support_confidence && intersectionOverUnion(box,d)>policy.match_iou));
  for (const box of [...detail].sort((a,b)=>b.confidence-a.confidence)) {
    if (box.confidence<policy.detail_confidence) continue;
    const side=Math.sqrt((box.x2-box.x1)*(box.y2-box.y1))*640/Math.max(width,height);
    if (side>policy.max_normalized_side) continue;
    if (kept.every(k=>intersectionOverUnion(box,k)<=policy.match_iou)) kept.push(box);
    if (kept.length>=300) break;
  }
  return kept.sort((a,b)=>b.confidence-a.confidence);
}

/** Prepares a 224x224 RGB tensor from an anatomical head/upper-body crop for gender classification */
export function cropToTensor224(sourceImage, x1, y1, x2, y2) {
  const boxW = Math.max(1, x2 - x1);
  const boxH = Math.max(1, y2 - y1);
  
  // Head, face, and hair features are located in the upper portion of a detected person.
  // Using an aspect-ratio-preserving square crop around the upper body prevents distortions.
  let cropH, side, cx, cy;
  if (boxH > boxW * 1.2) {
    cropH = boxH * 0.45;
    side = Math.min(boxW, cropH);
    cx = x1 + boxW / 2;
    cy = y1 + cropH / 2;
  } else {
    side = Math.min(boxW, boxH);
    cx = x1 + boxW / 2;
    cy = y1 + side / 2;
  }
  
  const imgW = sourceImage.width;
  const imgH = sourceImage.height;
  const safeSide = Math.max(2, Math.min(side, Math.min(imgW, imgH)));
  
  const sx = Math.max(0, Math.min(imgW - safeSide, cx - safeSide / 2));
  const sy = Math.max(0, Math.min(imgH - safeSide, cy - safeSide / 2));
  const sw = Math.min(safeSide, imgW - sx);
  const sh = Math.min(safeSide, imgH - sy);
  
  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = 224;
  cropCanvas.height = 224;
  const ctx = cropCanvas.getContext('2d', { willReadFrequently: true });
  
  ctx.drawImage(sourceImage, sx, sy, sw, sh, 0, 0, 224, 224);
  const imgData = ctx.getImageData(0, 0, 224, 224).data;
  const data = rgbaToCHW(imgData, 224, 224);
  return new ort.Tensor('float32', data, [1, 3, 224, 224]);
}

export function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}
