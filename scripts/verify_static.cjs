/** Vercel build check. No pip, GPU, npm install or external backend needed. */
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const root = path.resolve(__dirname, '..');
const publicDir = path.join(root, 'public');
for (const file of ['index.html', 'app.js', 'detector.mjs', 'self-report.mjs', 'styles.css', 'model.json', 'models/person.onnx', 'vendor/ort.wasm.min.js', 'vendor/ort-wasm-simd-threaded.mjs', 'vendor/ort-wasm-simd-threaded.wasm']) {
  if (!fs.existsSync(path.join(publicDir, file))) throw new Error(`Missing deployment file: ${file}`);
}
const model = JSON.parse(fs.readFileSync(path.join(publicDir, 'model.json'), 'utf8'));
const bytes = fs.readFileSync(path.join(publicDir, 'models/person.onnx'));
if (crypto.createHash('sha256').update(bytes).digest('hex') !== model.onnx_sha256) throw new Error('ONNX model checksum mismatch');
if (model.gender_model_file && fs.existsSync(path.join(publicDir, model.gender_model_file))) {
  const genderBytes = fs.readFileSync(path.join(publicDir, model.gender_model_file));
  if (crypto.createHash('sha256').update(genderBytes).digest('hex') !== model.gender_onnx_sha256) throw new Error('Gender ONNX model checksum mismatch');
}
if (bytes.length !== model.onnx_bytes || model.class_names.join() !== 'person' || ![640,1024].includes(model.input_size)) throw new Error('Unexpected model metadata');
if (model.confidence_policy !== 'fixed_validation_selected' || model.selection_used_test_predictions !== false) throw new Error('Unverified inference policy');
if (![5,84].includes(model.output_channels) || !(model.confidence > 0 && model.confidence < 1)) throw new Error('Unsupported output layout or threshold');
const html = fs.readFileSync(path.join(publicDir,'index.html'),'utf8');
if (/type=["']range["']|id=["']confidence["']/.test(html)) throw new Error('Per-image threshold controls must stay removed');
const selectionBytes = fs.readFileSync(path.join(root,'verification/deployment_selection.json'));
const normalizedSelection = selectionBytes.toString('utf8').replace(/\r\n/g, '\n');
if (crypto.createHash('sha256').update(normalizedSelection, 'utf8').digest('hex') !== model.selection_sha256) throw new Error('Selection provenance mismatch');
const selection=JSON.parse(normalizedSelection);
if (selection.input_size!==model.input_size || selection.selected.confidence!==model.confidence || selection.selected.weights_sha256!==model.checkpoint_sha256) throw new Error('Model and selected inference policy disagree');
if ((selection.selected.inference_mode||'single_scale')!==(model.inference_mode||'single_scale')) throw new Error('Inference mode disagrees with validation selection');
for (const [key,value] of Object.entries(selection.selected.fusion||{})) {
  if (model.fusion?.[key]!==value) throw new Error(`Detail merge parameter mismatch: ${key}`);
}
console.log(JSON.stringify({status: 'PASS', output: 'public', onnx_bytes: bytes.length, source_checkpoint_sha256: model.checkpoint_sha256, server_backend_required: false}, null, 2));
