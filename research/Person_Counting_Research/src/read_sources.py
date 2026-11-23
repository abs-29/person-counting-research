"""Extract every page of the supplied PDFs without changing the source files."""
from pathlib import Path
import json
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Person_Counting_Research' / 'results' / 'sources'
OUT.mkdir(parents=True, exist_ok=True)
metadata = []
for name in ['Literature_Review_VLM_Person_Counting.pdf', 'VLM_Literature_Review_Table (1).pdf']:
    source = ROOT / name
    reader = PdfReader(source)
    pages = [page.extract_text(extraction_mode='layout') for page in reader.pages]
    target = OUT / (source.stem + '.txt')
    target.write_text('\n\n'.join(f'--- PAGE {i+1} ---\n{text}' for i, text in enumerate(pages)), encoding='utf-8')
    metadata.append({'file': name, 'pages': len(pages), 'text_characters': sum(map(len, pages))})
(OUT / 'source_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(json.dumps(metadata, indent=2))
