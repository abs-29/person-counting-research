"""Read every source image; preserve originals. No model or invented labels.

Run: python Person_Counting_Research/src/audit_dataset.py --root . --workers 8
Outputs are an inventory, a per-image CSV, duplicate candidates and JSON summary.
Perceptual matches are review candidates, never proof of shared identity/content.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import PIL
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff', '.gif'}
FIELDS = ['path', 'source_folder', 'bytes', 'format', 'width', 'height', 'mode',
          'decode_ok', 'error', 'warnings', 'sha256', 'pixel_sha256', 'dhash',
          'exact_duplicate_of', 'pixel_duplicate_of', 'annotation_path',
          'annotation_type', 'person_count', 'eligible_labeled', 'exclusion_reason']


def inspect_image(item):
    root, path = item
    relative = path.relative_to(root).as_posix()
    row = dict.fromkeys(FIELDS, '')
    row.update(path=relative, source_folder=relative.split('/')[0], bytes=path.stat().st_size,
               decode_ok=False, eligible_labeled=False, annotation_type='NONE_FOUND',
               exclusion_reason='missing_ground_truth')
    try:
        raw = path.read_bytes()
        row['sha256'] = hashlib.sha256(raw).hexdigest()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with Image.open(io.BytesIO(raw)) as im:
                row.update(format=im.format, width=im.width, height=im.height, mode=im.mode)
                im.load()  # Full decode; truncated JPEG loading is NOT enabled.
                try:
                    rgb = ImageOps.exif_transpose(im).convert('RGB')
                except (SyntaxError, ValueError, OSError) as exc:
                    # Broken EXIF need not mean broken image pixels. Preserve
                    # source orientation and flag it for manual review.
                    rgb = im.convert('RGB')
                    row['warnings'] = f'EXIF_ORIENTATION_UNREADABLE: {type(exc).__name__}: {exc}'
                pixel_hash = hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode())
                pixel_hash.update(rgb.tobytes())
                row['pixel_sha256'] = pixel_hash.hexdigest()
                small = rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS).tobytes()
                bits = [small[y * 9 + x] > small[y * 9 + x + 1] for y in range(8) for x in range(8)]
                row['dhash'] = f'{sum(int(b) << i for i, b in enumerate(bits)):016x}'
                row['decode_ok'] = True
            row['warnings'] = ' | '.join(filter(None, [row['warnings']] + [str(w.message) for w in caught]))
    except Exception as exc:
        row.update(error=f'{type(exc).__name__}: {exc}', exclusion_reason='decode_failure;missing_ground_truth')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / 'Person_Counting_Research' / 'results'
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    inventory, images = [], []
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {'Person_Counting_Research', '.git', '.codex', '.agents'})
        for name in sorted(names):
            path = Path(base) / name
            entry = {'path': path.relative_to(root).as_posix(), 'extension': path.suffix.lower(), 'bytes': path.stat().st_size}
            inventory.append(entry)
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(path)
    with (out / 'file_inventory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'extension', 'bytes'])
        writer.writeheader()
        writer.writerows(inventory)
    # This audit is explicitly for the supplied image-only folder. Refuse to
    # silently ignore newly supplied labels: a format-aware adapter is needed.
    annotation_candidates = [r for r in inventory if r['extension'] in {'.json', '.jsonl', '.txt', '.csv', '.xml', '.mat', '.yaml', '.yml', '.parquet', '.h5', '.hdf5', '.zip', '.tar', '.gz'}]
    if annotation_candidates:
        raise RuntimeError('Annotation/archive files detected. Inspect and implement their format before rerunning: ' + str(annotation_candidates[:10]))
    rows, exact_seen, pixels_seen = [], {}, {}
    print(json.dumps({'phase': 'full_decode_started', 'images': len(images), 'workers': args.workers}), flush=True)
    with (out / 'dataset_audit.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for number, row in enumerate(pool.map(inspect_image, ((root, p) for p in images)), 1):
                if row['sha256']:
                    row['exact_duplicate_of'] = exact_seen.get(row['sha256'], '')
                    exact_seen.setdefault(row['sha256'], row['path'])
                if row['pixel_sha256']:
                    row['pixel_duplicate_of'] = pixels_seen.get(row['pixel_sha256'], '')
                    pixels_seen.setdefault(row['pixel_sha256'], row['path'])
                writer.writerow(row)
                rows.append(row)
                if number % 2000 == 0 or number == len(images):
                    progress = {'phase': 'full_decode', 'checked': number, 'total': len(images), 'seconds': round(time.time()-start, 1)}
                    (out / 'audit_progress.json').write_text(json.dumps(progress), encoding='utf-8')
                    print(json.dumps(progress), flush=True)
                    f.flush()
    # Exhaustive candidate lookup for 64-bit dHash distance <=4. Splitting
    # 64 bits into five disjoint bands guarantees at least one identical band.
    # Compare unique dHashes only; expand equivalence via separate duplicate file.
    hashes, hash_representatives = {}, []
    for row in rows:
        if row['decode_ok']:
            value = int(row['dhash'], 16)
            if value not in hashes:
                hashes[value] = row['path']
                hash_representatives.append((value, row['path']))
    buckets = [defaultdict(list) for _ in range(5)]
    bands = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    near_count = 0
    with (out / 'perceptual_candidates.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['path_a', 'path_b', 'dhash_distance', 'status'])
        for i, (value, path) in enumerate(hash_representatives):
            candidates = set()
            for b, (shift, width) in enumerate(bands):
                candidates.update(buckets[b][(value >> shift) & ((1 << width)-1)])
            for j in sorted(candidates):
                previous, previous_path = hash_representatives[j]
                distance = (value ^ previous).bit_count()
                if distance <= 4:
                    writer.writerow([previous_path, path, distance, 'UNVERIFIED_SIMILARITY'])
                    near_count += 1
            for b, (shift, width) in enumerate(bands):
                buckets[b][(value >> shift) & ((1 << width)-1)].append(i)
            if i % 20000 == 0:
                print(json.dumps({'phase': 'near_duplicate_search', 'unique_hashes_checked': i, 'candidates': near_count}), flush=True)
    with (out / 'duplicate_members.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'exact_duplicate_of', 'pixel_duplicate_of', 'same_dhash_representative'])
        for row in rows:
            representative = hashes.get(int(row['dhash'], 16), '') if row['dhash'] else ''
            if row['exact_duplicate_of'] or row['pixel_duplicate_of'] or representative != row['path']:
                writer.writerow([row['path'], row['exact_duplicate_of'], row['pixel_duplicate_of'], representative])
    valid = [r for r in rows if r['decode_ok']]
    folder_counts = {}
    for folder in sorted({r['source_folder'] for r in rows}):
        group = [r for r in rows if r['source_folder'] == folder]
        folder_counts[folder] = {'images': len(group), 'decode_valid': sum(r['decode_ok'] for r in group), 'bytes': sum(r['bytes'] for r in group)}
    resolution_counts = Counter(f"{r['width']}x{r['height']}" for r in valid)
    with (out / 'resolution_distribution.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['resolution', 'images'])
        writer.writerows(resolution_counts.most_common())
    summary = {
        'status': 'AUDIT_COMPLETE_TRAINING_BLOCKED_MISSING_LABELS',
        'root': str(root), 'source_files': len(inventory), 'image_files': len(rows),
        'image_bytes': sum(r['bytes'] for r in rows), 'folders': folder_counts,
        'decode_valid_images': len(valid), 'decode_failed_images': len(rows)-len(valid),
        'images_with_decode_warnings': sum(bool(r['warnings']) for r in rows),
        'unique_valid_file_sha256': len({r['sha256'] for r in valid}),
        'exact_duplicate_excess_valid': sum(bool(r['exact_duplicate_of']) for r in valid),
        'unique_valid_decoded_pixels': len(pixels_seen),
        'decoded_pixel_duplicate_excess': sum(bool(r['pixel_duplicate_of']) for r in valid),
        'unique_dhash_values': len(hashes), 'near_dhash_pairs_distance_1_to_4': near_count,
        'same_dhash_excess': len(valid)-len(hashes),
        'annotation_files': 0, 'usable_unique_labeled_images': 0,
        'actual_train_images': 0, 'actual_validation_images': 0, 'actual_test_images': 0,
        'minimum_train': 8000, 'training_label_deficit': 8000,
        'minimum_total_for_80_10_10': 10000, 'eligible_pool_deficit': 10000,
        'semantic_label_validation': 'NOT_POSSIBLE_NO_LABELS',
        'source_license_status': 'NOT_SUPPLIED_NOT_VERIFIED_FROM_FOLDER_NAMES',
        'perceptual_limitations': 'dHash <=4 candidate screening only; misses crops, mirrored views and some resized/reencoded variants. Same hash is not proof of duplication. No automatic semantic labels.',
        'seconds': round(time.time()-start, 2),
        'environment': {'python': sys.version, 'pillow': PIL.__version__, 'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'disk_free_bytes': shutil.disk_usage(root).free},
    }
    (out / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'audit_progress.json').write_text(json.dumps({'phase': 'COMPLETE', 'checked': len(rows), 'total': len(rows)}), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
