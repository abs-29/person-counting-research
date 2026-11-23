"""Package executed audit artifacts without copying the 16.6 GB source dataset."""
import hashlib
import json
import zipfile
from pathlib import Path

project=Path(__file__).resolve().parents[1]
manifest=[]
for path in sorted(project.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix=='.part':
        continue
    if path.name=='annotations_trainval2017.verified.zip':
        continue  # Kept locally; verified upstream download recorded in report.
    if path.name=='artifact_manifest.json':
        continue
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    manifest.append({'path':path.relative_to(project).as_posix(),'bytes':path.stat().st_size,'sha256':sha})
(project/'results/artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
archive=project.parent/'Person_Counting_Research_Audit.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for row in manifest:
        path=project/row['path']
        z.write(path,Path(project.name)/row['path'])
    z.write(project/'results/artifact_manifest.json',project.name+'/results/artifact_manifest.json')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'files':len(manifest)+1,'archive_crc_check':'PASS','original_images_copied':False},indent=2))
