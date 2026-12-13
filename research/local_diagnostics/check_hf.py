import urllib.request
import json

for split in ['train/man', 'train/woman', 'valid/man', 'valid/woman']:
    url = f"https://huggingface.co/api/datasets/cledoux42/GenderClassify/tree/main/Gender3/{split}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            print(f"{split}: {len(data)} items")
    except Exception as e:
        print(f"{split}: error {e}")
