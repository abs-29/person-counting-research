import json, hashlib, re
from pathlib import Path

root = Path('Person_Counting_Vercel')
pub = root / 'public'
model = json.loads((pub / 'model.json').read_text(encoding='utf-8'))
person_bytes = (pub / 'models/person.onnx').read_bytes()
assert hashlib.sha256(person_bytes).hexdigest() == model['onnx_sha256'], 'person sha'
gender_bytes = (pub / 'models/gender.onnx').read_bytes()
assert hashlib.sha256(gender_bytes).hexdigest() == model['gender_onnx_sha256'], 'gender sha'
html = (pub / 'index.html').read_text(encoding='utf-8')
assert not re.search(r'type=["\']range["\']|id=["\']confidence["\']', html), 'range slider found'
sel_bytes = (root / 'verification/deployment_selection.json').read_bytes()
norm_sel = sel_bytes.decode('utf-8').replace('\r\n', '\n')
assert hashlib.sha256(norm_sel.encode('utf-8')).hexdigest() == model['selection_sha256'], 'selection sha'
print('VERIFICATION PASS: All model, gender, selection, and HTML requirements satisfied!')
