import test from 'node:test';
import assert from 'node:assert/strict';
import { letterbox, nms, decodePersonOutput, rgbaToCHW, mergeDetailDetections, softmax } from '../public/detector.mjs';

test('letterbox keeps the full non-square scene and reverses padding', () => {
  const transform = letterbox(640, 480);
  assert.deepEqual(transform, { ratio: 1, resizedWidth: 640, resizedHeight: 480, padX: 0, padY: 0, tensorWidth:640, tensorHeight:480, size: 640 });
  const boxes = decodePersonOutput(new Float32Array([320, 320, 100, 100, 0.8]), [1, 5, 1], transform, 640, 480);
  assert.equal(boxes.length, 1);
  assert.equal(boxes[0].y1, 270);
});
test('NMS removes duplicate detections but retains separate people', () => {
  const a = { index: 0, x1: 0, y1: 0, x2: 100, y2: 100, confidence: 0.9 };
  const b = { ...a, index: 1, x1: 1, confidence: 0.8 };
  const c = { ...a, index: 2, x1: 200, x2: 300, confidence: 0.7 };
  assert.deepEqual(nms([b, c, a]).map(box => box.index), [0, 2]);
});
test('score boundary, malformed boxes and wrong class layout are rejected', () => {
  const transform = letterbox(640, 640);
  assert.equal(decodePersonOutput(new Float32Array([100, 100, 30, 30, 0.25]), [1, 5, 1], transform, 640, 640).length, 0);
  assert.equal(decodePersonOutput(new Float32Array([100, 100, -30, 30, 0.9]), [1, 5, 1], transform, 640, 640).length, 0);
  assert.throws(() => decodePersonOutput(new Float32Array(85), [1, 85, 1], transform, 640, 640));
});
test('COCO output counts only candidates whose winning class is person', () => {
  const data = new Float32Array(84 * 2);
  data.set([100, 400, 100, 400, 30, 30, 60, 60, 0.8, 0.7]);
  data[6 * 2 + 1] = 0.95; // Second candidate is class 2, car.
  const result = decodePersonOutput(data, [1,84,2], letterbox(640,640), 640,640);
  assert.equal(result.length, 1);
  assert.equal(result[0].x1, 85);
});
test('many weak and duplicate candidates cannot inflate a fixed-policy count', () => {
  const n = 1000, data = new Float32Array(5 * n);
  for (let i = 0; i < n; i++) {
    data[i] = 200; data[n+i] = 200; data[2*n+i] = 100; data[3*n+i] = 100;
    data[4*n+i] = i < 3 ? 0.8 : 0.1;
  }
  assert.equal(decodePersonOutput(data, [1,5,n], letterbox(640,640),640,640,0.25,0.7).length, 1);
});
test('RGB is normalized into NCHW channel order', () => {
  assert.deepEqual([...rgbaToCHW(new Uint8Array([255, 0, 128, 255]), 1)], [1, 0, Math.fround(128 / 255)]);
});
test('detail merge preserves base detections and adds each distinct detail box once', () => {
  const box = (x, y, w, h, confidence) => ({x1: x, y1: y, x2: x+w, y2: y+h, confidence});
  const base = [box(10,10,50,100,0.9), box(200,200,20,20,0.25)];
  const distinct = box(100,100,100,200,0.7);
  const small = box(400,400,10,20,0.6);
  const detail = [box(11,11,50,100,0.8), small, box(400,400,10,20,0.5),
    distinct, box(450,450,10,20,0.34)];
  const policy = {consensus_floor: 0.5, support_confidence: 0.15, detail_confidence: 0.35,
    max_normalized_side: 32, match_iou: 0.5};
  assert.deepEqual(mergeDetailDetections(base, detail, 640, 640, policy),
    [base[0], distinct, small, base[1]]);
});

test('softmax converts logits to valid probability distribution summing to 1', () => {
  const probs = softmax([2.0, 1.0]);
  assert.ok(probs[0] > probs[1]);
  assert.ok(Math.abs(probs[0] + probs[1] - 1.0) < 1e-5);
});
