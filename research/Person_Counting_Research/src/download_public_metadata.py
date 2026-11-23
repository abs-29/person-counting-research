"""Download public annotation/metadata only. Never upload local images.

TLS certificate verification remains enabled. Partial downloads keep .part suffix.
"""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--url', required=True)
parser.add_argument('--name', required=True)
args = parser.parse_args()
if not args.url.startswith('https://') or Path(args.name).name != args.name:
    raise ValueError('Use HTTPS and a plain output filename.')
folder = Path(__file__).resolve().parents[1] / 'results' / 'public_metadata'
folder.mkdir(parents=True, exist_ok=True)
target = folder / args.name
partial = target.with_suffix(target.suffix + '.part')
start = time.time()
request = urllib.request.Request(args.url, headers={'User-Agent': 'PersonCountingResearch/1.0'})
with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as out:
    expected = response.headers.get('Content-Length')
    shutil.copyfileobj(response, out, length=1024*1024)
if expected and partial.stat().st_size != int(expected):
    raise RuntimeError('Download size mismatch; kept .part for inspection.')
partial.replace(target)
record = {'url': args.url, 'file': target.name, 'bytes': target.stat().st_size,
          'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest(),
          'seconds': round(time.time()-start, 2), 'private_data_uploaded': False}
target.with_suffix(target.suffix + '.provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
print(json.dumps(record, indent=2))
