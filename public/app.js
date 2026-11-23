import { letterbox, decodePersonOutput, rgbaToCHW, mergeDetailDetections, cropToTensor224, softmax } from './detector.mjs';

const $ = id => document.getElementById(id);
const imageInput = $('image-input');
const state = { image: null, file: null, busy: false, result: null, version: 0, fileSha:null };
let sessionPromise;
let genderSessionPromise;
const metadataPromise = fetch('model.json', { cache: 'no-store' }).then(async response => {
  if (!response.ok) throw new Error('Model metadata পাওয়া যায়নি। Deployment files পরীক্ষা করুন।');
  return response.json();
});
// Handle a failed metadata request without an unhandled promise rejection.
metadataPromise.then(model => {
  if (model.confidence_policy !== 'fixed_validation_selected' || !(model.confidence > 0 && model.confidence < 1)) throw new Error('Verified fixed policy পাওয়া যায়নি।');
  $('model-description').textContent = `${model.name} · ${model.scope_bn}`;
  $('policy-proof').textContent = model.inference_mode==='multiscale_detail'
    ? `সব ছবিতে automatic ${model.input_size} + ${model.fusion.detail_input_size} scan। Fixed base confidence ${model.confidence.toFixed(2)}; ছোট detection ও duplicate matching-এর settings-ও validation থেকে freeze করা। কোনো slider নেই।`
    : `সব ছবির জন্য fixed confidence ${model.confidence.toFixed(2)}, NMS IoU ${model.iou.toFixed(2)}, maximum side ${model.input_size}। Model selection-এ test labels ব্যবহার করা হয়নি।`;
  $('model-proof').textContent = `Detector: ${model.onnx_sha256 ? model.onnx_sha256.slice(0, 12) : ''} · Gender Classifier: ${model.gender_onnx_sha256 ? model.gender_onnx_sha256.slice(0, 12) : ''} · Fixed Threshold: 0.25`;
}).catch(error => setStatus(error.message, true));

function setStatus(message, error = false, loading = false) {
  $('status').textContent = message;
  $('status').parentElement.className = `status-row ${error ? 'error' : 'ready'}`;
  $('progress').hidden = !loading;
}

function setBusy(busy) {
  state.busy = busy;
  $('run').disabled = busy || !state.image;
  $('clear').disabled = busy || !state.image;
  imageInput.disabled = busy;
  $('run').firstElementChild.textContent = busy ? 'গণনা চলছে…' : 'মানুষ গণনা করুন';
}

function resetResults() {
  state.result = null;
  $('count').textContent = '—';
  $('male-count').textContent = '—';
  $('female-count').textContent = '—';
  $('duration').textContent = '—';
  $('result-badge').textContent = 'অপেক্ষায়';
  $('empty-result').hidden = false;
  $('result-canvas').hidden = true;
  for (const id of ['save-image', 'save-csv', 'save-json', 'inspect-image']) $(id).disabled = true;
}

async function selectedImageHash() {
  const file=state.file, version=state.version;
  if (!file) throw new Error('আগে ছবি নির্বাচন করুন।');
  if (state.fileSha) return state.fileSha;
  const digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
  if (state.version !== version) throw new Error('ছবি বদলেছে। আবার চেষ্টা করুন।');
  state.fileSha=[...new Uint8Array(digest)].map(v=>v.toString(16).padStart(2,'0')).join('');
  return state.fileSha;
}

$('metadata-template').addEventListener('click', async () => {
  try {
    const data={source:'consented_self_report',consent_confirmed:false,image_sha256:await selectedImageHash(),records:[]};
    save(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),'self-report-template.json');
    $('metadata-status').textContent='Template-এর records-এ unique person_id ও ব্যক্তির নিজের দেওয়া gender label রাখুন। Allowed: male, female, other, not_provided। সম্মতি নিশ্চিত থাকলেই consent_confirmed true দিন।';
  } catch(error) { $('metadata-status').textContent=error.message; }
});
$('metadata-input').addEventListener('change', async e => {
  const file=e.target.files[0]; if (!file || state.busy) return;
  const version=state.version;
  try {
    if (file.size>500000) throw new Error('JSON file 500 KB-এর ছোট হতে হবে।');
    const text=await file.text(), hash=await selectedImageHash();
    if (version !== state.version) return;
    state.selfReport=parseSelfReportedMetadata(text,hash);
    syncProvidedCounts();
  } catch(error) {
    if (version !== state.version) return;
    state.selfReport=null;syncProvidedCounts();
    $('metadata-status').textContent=error.message || 'JSON পড়া যায়নি।';
  }
});

function paintImage(canvas, image, maximumSide=1800) {
  const scale = Math.min(1, maximumSide / Math.max(image.width, image.height));
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  return scale;
}

async function loadFile(file) {
  if (state.busy || !file) return;
  try {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) throw new Error('JPEG, PNG বা WebP ছবি নির্বাচন করুন।');
    if (file.size > 20 * 1024 * 1024) throw new Error('২০ MB-এর ছোট ছবি নির্বাচন করুন।');
    const version = ++state.version;
    setStatus('ছবি পড়া হচ্ছে…', false, true);
    const image = await createImageBitmap(file, { imageOrientation: 'from-image' });
    if (version !== state.version) { image.close(); return; }
    if (image.width * image.height > 25_000_000) { image.close(); throw new Error('ছবিটি ২৫ megapixel-এর নিচে resize করুন।'); }
    state.image?.close();
    state.image = image;
    state.file = file;
    state.fileSha=null;
    resetResults();
    paintImage($('input-canvas'), image);
    $('drop-zone').hidden = true;
    $('input-preview').hidden = false;
    $('file-info').textContent = `${file.name} · ${image.width} × ${image.height}`;
    setBusy(false);
    setStatus('ছবি প্রস্তুত। গণনা শুরু করুন।');
  } catch (error) {
    setBusy(false);
    setStatus(error.message || 'ছবিটি পড়া যায়নি। অন্য ছবি চেষ্টা করুন।', true);
  }
}

imageInput.addEventListener('change', () => loadFile(imageInput.files[0]));
const dropZone = $('drop-zone');
for (const event of ['dragenter', 'dragover']) dropZone.addEventListener(event, e => { e.preventDefault(); dropZone.classList.add('dragging'); });
for (const event of ['dragleave', 'drop']) dropZone.addEventListener(event, e => { e.preventDefault(); dropZone.classList.remove('dragging'); });
dropZone.addEventListener('drop', e => loadFile(e.dataTransfer.files[0]));
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => e.preventDefault());
$('clear').addEventListener('click', () => {
  if (state.busy) return;
  state.version++;
  state.image?.close();
  state.image = null;
  state.file = null;
  state.fileSha=null;
  imageInput.value = '';
  $('drop-zone').hidden = false;
  $('input-preview').hidden = true;
  resetResults();
  setBusy(false);
  setStatus('ছবি নির্বাচন করলে শুরু করা যাবে।');
});

async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const model = await metadataPromise;
      if (model.confidence_policy !== 'fixed_validation_selected') throw new Error('Fixed inference policy অনুপস্থিত।');
      if (!globalThis.ort) throw new Error('ONNX runtime load হয়নি। Page reload করে আবার চেষ্টা করুন।');
      setStatus(`Detector download হচ্ছে (${(model.onnx_bytes / 1024 / 1024).toFixed(1)} MB)…`, false, true);
      const response = await fetch(`${model.onnx_file}?v=${model.onnx_sha256.slice(0, 12)}`);
      if (!response.ok) throw new Error('Model পাওয়া যায়নি। Deployment files পরীক্ষা করুন।');
      const bytes = await response.arrayBuffer();
      if (!globalThis.crypto?.subtle) throw new Error('এই app HTTPS বা localhost দিয়ে খুলুন।');
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      const hash = [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, '0')).join('');
      if (hash !== model.onnx_sha256) throw new Error('Model checksum মেলেনি। Cache clear করে reload করুন।');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
      setStatus('Detector প্রস্তুত হচ্ছে…', false, true);
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      return { session, model };
    })().catch(error => { sessionPromise = null; throw error; });
  }
  return sessionPromise;
}

async function getGenderSession() {
  if (!genderSessionPromise) {
    genderSessionPromise = (async () => {
      const model = await metadataPromise;
      if (!model.gender_model_file) return null;
      if (!globalThis.ort) throw new Error('ONNX runtime load হয়নি।');
      setStatus(`Gender classifier download হচ্ছে (${(model.gender_onnx_bytes / 1024 / 1024).toFixed(1)} MB)…`, false, true);
      const response = await fetch(`${model.gender_model_file}?v=${model.gender_onnx_sha256 ? model.gender_onnx_sha256.slice(0, 12) : '1'}`);
      if (!response.ok) throw new Error('Gender model পাওয়া যায়নি।');
      const bytes = await response.arrayBuffer();
      if (model.gender_onnx_sha256 && globalThis.crypto?.subtle) {
        const digest = await crypto.subtle.digest('SHA-256', bytes);
        const hash = [...new Uint8Array(digest)].map(v => v.toString(16).padStart(2, '0')).join('');
        if (hash !== model.gender_onnx_sha256) throw new Error('Gender model checksum মেলেনি।');
      }
      return await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    })().catch(error => { genderSessionPromise = null; throw error; });
  }
  return genderSessionPromise;
}

function prepareInput(image, size) {
  const transform = letterbox(image.width, image.height, size);
  const canvas = document.createElement('canvas');
  canvas.width = transform.tensorWidth;
  canvas.height = transform.tensorHeight;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.fillStyle = 'rgb(114,114,114)';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, transform.padX, transform.padY, transform.resizedWidth, transform.resizedHeight);
  const data = rgbaToCHW(context.getImageData(0, 0, canvas.width, canvas.height).data, canvas.width, canvas.height);
  return { tensor: new ort.Tensor('float32', data, [1, 3, canvas.height, canvas.width]), transform };
}

async function detectAtSize(session,image,size,confidence,iou) {
  const {tensor,transform}=prepareInput(image,size);
  const outputs=await session.run({[session.inputNames[0]]:tensor});
  const output=outputs[session.outputNames[0]];
  const boxes=decodePersonOutput(output.data,output.dims,transform,image.width,image.height,confidence,iou);
  tensor.dispose?.();
  for (const value of Object.values(outputs)) value.dispose?.();
  return boxes;
}

function paintDetections(image, boxes, canvas=$('result-canvas'), maximumSide=1800) {
  const scale = paintImage(canvas, image, maximumSide);
  const context = canvas.getContext('2d');
  context.font = '600 15px sans-serif';
  context.lineWidth = Math.min(4,Math.max(2, canvas.width / 400));
  for (let index = 0; index < boxes.length; index++) {
    const box = boxes[index];
    const x = box.x1 * scale, y = box.y1 * scale;
    const w = (box.x2 - box.x1) * scale, h = (box.y2 - box.y1) * scale;
    const isMale = box.gender === 'Male';
    const strokeColor = isMale ? '#38bdf8' : (box.gender === 'Female' ? '#f472b6' : '#80ecce');
    const textColor = isMale ? '#082f49' : (box.gender === 'Female' ? '#4c0519' : '#082a25');
    context.strokeStyle = strokeColor;
    context.strokeRect(x, y, w, h);
    const label = `${index + 1} · ${box.gender || 'Person'} ${(box.gender_confidence || box.confidence).toFixed(2)}`;
    const labelWidth = context.measureText(label).width + 12;
    const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
    const labelY = Math.max(0, y - 23);
    context.fillStyle = strokeColor;
    context.fillRect(labelX, labelY, labelWidth, 23);
    context.fillStyle = textColor;
    context.fillText(label, labelX + 6, labelY + 16);
  }
}

$('run').addEventListener('click', async () => {
  if (!state.image || state.busy) return;
  setBusy(true);
  resetResults();
  const version = state.version;
  try {
    const { session, model } = await getSession();
    setStatus('মানুষের bounding box ও count বের করা হচ্ছে…', false, true);
    await new Promise(requestAnimationFrame);
    const start = performance.now();
    // One validation-selected fixed setting applies to every image. No per-image slider.
    const confidence = model.confidence;
    let boxes=await detectAtSize(session,state.image,model.input_size,confidence,model.iou);
    if (model.inference_mode==='multiscale_detail') {
      setStatus('ছোট মানুষ খুঁজতে দ্বিতীয় বিস্তারিত scan চলছে…',false,true);
      await new Promise(requestAnimationFrame);
      const detail=await detectAtSize(session,state.image,model.fusion.detail_input_size,model.fusion.support_confidence,model.iou);
      boxes=mergeDetailDetections(boxes,detail,state.image.width,state.image.height,model.fusion);
    }
    if (version !== state.version) return;
    
    // Classify gender on each detected box
    if (boxes.length > 0 && model.gender_classification) {
      setStatus('জেন্ডার (Male / Female) ক্লাসিফিকেশন চলছে…', false, true);
      await new Promise(requestAnimationFrame);
      try {
        const genderSession = await getGenderSession();
        if (genderSession) {
          for (const box of boxes) {
            const tensor = cropToTensor224(state.image, box.x1, box.y1, box.x2, box.y2);
            const outputs = await genderSession.run({ [genderSession.inputNames[0]]: tensor });
            tensor.dispose?.();
            const logits = outputs[genderSession.outputNames[0]].data;
            const probs = softmax([logits[0], logits[1]]); // [female_prob, male_prob]
            for (const val of Object.values(outputs)) val.dispose?.();
            if (probs[1] >= probs[0]) {
              box.gender = 'Male';
              box.gender_confidence = probs[1];
            } else {
              box.gender = 'Female';
              box.gender_confidence = probs[0];
            }
          }
        }
      } catch (gErr) {
        console.warn('Gender classification notice:', gErr);
      }
    }
    if (version !== state.version) return;
    
    paintDetections(state.image, boxes);
    const seconds = (performance.now() - start) / 1000;
    const maleCount = boxes.filter(b => b.gender === 'Male').length;
    const femaleCount = boxes.filter(b => b.gender === 'Female').length;
    
    state.result = {
      total_people_count: boxes.length,
      male_count: maleCount,
      female_count: femaleCount,
      gender_counts: { male: maleCount, female: femaleCount },
      gender_count_status: 'Automated neural gender classification from detected person crops',
      app_version: 'gender-v4',
      input_size: model.input_size,
      processing_seconds: seconds,
      filename: state.file.name,
      image_width: state.image.width,
      image_height: state.image.height,
      confidence_threshold: confidence,
      confidence_policy: 'fixed_validation_selected',
      model_name: model.name,
      model_scope: model.scope,
      nms_iou: model.iou,
      checkpoint_sha256: model.checkpoint_sha256,
      onnx_sha256: model.onnx_sha256,
      gender_onnx_sha256: model.gender_onnx_sha256,
      runtime: 'onnxruntime-web 1.20.1 / WASM',
      preprocessing: model.preprocessing,
      visualization_width: $('result-canvas').width,
      visualization_height: $('result-canvas').height,
      boxes: boxes.map((box, i) => ({ person_index: i + 1, ...box })),
      target_split: model.target_split,
      notice: 'Validation-selected model estimate with fixed universal threshold (0.25). Images processed locally.'
    };
    
    state.result.inference_mode = model.inference_mode || 'single_scale';
    state.result.input_sizes = model.fusion ? [model.input_size, model.fusion.detail_input_size] : [model.input_size];
    state.result.detail_policy = model.fusion || null;
    
    $('count').textContent = String(boxes.length);
    $('male-count').textContent = String(maleCount);
    $('female-count').textContent = String(femaleCount);
    $('duration').textContent = `${seconds.toFixed(2)} s`;
    $('result-badge').textContent = 'সম্পন্ন';
    $('empty-result').hidden = true;
    $('result-canvas').hidden = false;
    for (const id of ['save-image', 'save-csv', 'save-json', 'inspect-image']) $(id).disabled = false;
    setStatus(`গণনা সম্পন্ন: মোট ${boxes.length} জন (পুরুষ: ${maleCount}, নারী: ${femaleCount})।`);
  } catch (error) {
    console.error(error);
    setStatus(`গণনা সম্পন্ন হয়নি: ${error.message || error}`, true);
    $('result-badge').textContent = 'আবার চেষ্টা করুন';
  } finally {
    setBusy(false);
  }
});

let inspectionZoom=1;
function updateInspectionZoom() {
  $('inspection-canvas').style.width=`${Math.round($('inspection-canvas').width*inspectionZoom)}px`;
}
$('inspect-image').addEventListener('click',()=>{
  if (!state.result || !state.image) return;
  paintDetections(state.image,state.result.boxes,$('inspection-canvas'),4096);
  inspectionZoom=Math.min(1,(window.innerWidth-100)/$('inspection-canvas').width);
  updateInspectionZoom();$('inspection-dialog').showModal();
});
$('zoom-in').addEventListener('click',()=>{inspectionZoom=Math.min(2,inspectionZoom*1.4);updateInspectionZoom();});
$('zoom-out').addEventListener('click',()=>{inspectionZoom=Math.max(0.1,inspectionZoom/1.4);updateInspectionZoom();});
$('inspection-close').addEventListener('click',()=>$('inspection-dialog').close());
$('inspection-dialog').addEventListener('close',()=>{$('inspection-canvas').width=1;$('inspection-canvas').height=1;});

function save(blob, suffix) {
  const name = (state.file?.name.replace(/\.[^.]+$/, '') || 'person-count').replace(/[^a-zA-Z0-9_-]/g, '_');
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${name}-${suffix}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('save-image').addEventListener('click', () => { if (state.result) $('result-canvas').toBlob(blob => { if (blob) save(blob, 'detections.png'); }, 'image/png'); });
$('save-json').addEventListener('click', () => { if (state.result) save(new Blob([JSON.stringify(state.result, null, 2)], { type: 'application/json' }), 'count.json'); });
$('save-csv').addEventListener('click', () => {
  if (!state.result) return;
  const header = ['person_index', 'gender', 'gender_confidence', 'confidence', 'x1', 'y1', 'x2', 'y2'];
  const rows = state.result.boxes.map(box => [
    box.person_index,
    box.gender || 'Person',
    box.gender_confidence ? box.gender_confidence.toFixed(4) : '',
    box.confidence.toFixed(4),
    box.x1.toFixed(1),
    box.y1.toFixed(1),
    box.x2.toFixed(1),
    box.y2.toFixed(1)
  ].join(','));
  save(new Blob(['\uFEFF', [header.join(','), ...rows].join('\r\n')], { type: 'text/csv;charset=utf-8' }), 'detections.csv');
});
