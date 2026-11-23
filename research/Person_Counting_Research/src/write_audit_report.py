"""Generate the Bangla audit handoff from real JSON/CSV artifacts."""
import csv
import json
from pathlib import Path

project=Path(__file__).resolve().parents[1]
out=project/'results'
s=json.loads((out/'audit_summary.json').read_text())
coco_path=out/'coco_recovery_summary.json'
coco=json.loads(coco_path.read_text()) if coco_path.exists() else None
eligible=coco['schema_eligible_before_near_duplicate_review'] if coco else 0
folder_rows='\n'.join(f"| `{k}` | {v['images']:,} | {v['decode_valid']:,} |" for k,v in s['folders'].items())
report=f'''# Dataset audit: বাস্তব execution-এর ফল

এই report source image scan, পূর্ণ pixel decode, content/pixel hashes, dHash candidate search এবং official SWiG annotation matching-এর ফল থেকে লেখা। সব source image অপরিবর্তিত আছে। Audit run: Windows local project folder; client date 2026-11-17 (Asia/Dhaka)।

## প্রকৃত image inventory

| Folder | JPG files | Pixels readable |
|---|---:|---:|
{folder_rows}
| **মোট** | **{s['image_files']:,}** | **{s['decode_valid_images']:,}** |

মূল folder-এ images ছাড়া ২টি supplied PDF, ১টি OGG এবং ১টি `.DS_Store` পাওয়া গেছে। প্রথম পূর্ণ scan-এ কোনো JSON/CSV/XML/TXT/MAT/YOLO label বা annotation archive ছিল না। Audio এই গবেষণার লিখিত request-এর অংশ হিসেবে transcribe করা হয়নি। Source images-এর মোট bytes {s['image_bytes']:,} (প্রায় {s['image_bytes']/2**30:.2f} GiB)।

সব {s['image_files']:,} image file পড়া হয়েছে; শুধু subset নয়। মূল decode + duplicate candidate pass-এর সময় {s['seconds']:.2f} seconds; subsequent EXIF recovery ও source matching এই timing-এর অতিরিক্ত।

## Corruption ও duplicate ফল

- শুরুতে ৪টি failure; ৩টিতে malformed EXIF-এর কারণে orientation operation ব্যর্থ হয়েছিল। Raw image pixels decode করা গেছে। Original file edit না করে fallback decoding দিয়ে উদ্ধার; orientation review প্রয়োজন।
- অবশিষ্ট unreadable file: `images_512/images_512/picking_65.jpg`।
- Byte-for-byte unique readable images: **{s['unique_valid_file_sha256']:,}**; অতিরিক্ত exact duplicate copies: **{s['exact_duplicate_excess_valid']:,}**।
- EXIF-normalized decoded pixels অনুযায়ী unique images: **{s['unique_valid_decoded_pixels']:,}**; redundant copies: **{s['decoded_pixel_duplicate_excess']:,}**। এই ২১৮-এর মধ্যে ২০০ exact copies অন্তর্ভুক্ত; যোগ করে ৪১৮ ধরা যাবে না।
- একই 64-bit dHash-এর অতিরিক্ত সদস্য: **{s['same_dhash_excess']:,}**। ভিন্ন dHash-এ distance 1–4 পাওয়া representative pairs: **{s['near_dhash_pairs_distance_1_to_4']:,}**। এগুলো review candidates, নিশ্চিত duplicate নয়। Crops, mirrored variants ও কিছু transformed duplicate miss হতে পারে।
- Dimensions/resolution-এর সম্পূর্ণ distribution `resolution_distribution.csv`-এ; filenames, raw dimensions, hashes, matching labels ও exclusion reason প্রতি image-এর CSV row-এ আছে।

## Official annotation উদ্ধার ও উপযোগিতা

Official repository থেকে SWiG train/dev/test JSON স্থানীয়ভাবে download হয়েছে; download URL, SHA-256 এবং byte sizes sidecar provenance files-এ আছে। Local `images_512`-এর **১,২৬,১০২/১,২৬,১০২** filename মিলে গেছে: train ৭৫,৭০২, dev ২৫,২০০, test ২৫,২০০। এগুলো **original dataset splits**, আমাদের research-এর ৮০/১০/১০ split নয়।

Source: https://github.com/allenai/swig । এটি semantic-role grounding dataset। Agent, item, tool, listener ইত্যাদি role-এর boxes থাকে; `agent` box একটি group-ও হতে পারে। Total person count নয়। Actual overlay-তে assembling_291.jpg-এর একটিমাত্র agent box একাধিক মানুষকে ঘিরছে। তাই ১টি role box = ১জন মানুষ ধরে labels তৈরি করা হয়নি।

Official grounded-role boxes মোট ২,৭৮,৬৮৬; degenerate/out-of-range ১৪টি। Local raw image dimensions ও annotation dimensions-এ ২,০৩৩টি mismatch; অনেক উদাহরণ width/height swapped, তাই orientation/transform না বুঝে coordinates বসানো যাবে না। এই labels দিয়ে total-person counting-এর eligible image **০**। Invalid boxes ও dimension issues-এর পূর্ণ তালিকা `swig_annotation_issues.json`-এ।

`val2017`-এর ৫,০০০ filenames COCO-style। Visual7W-এর official toolkit ৪৭,৩০০ COCO-derived image-এর কথা বলে, তবে `v7w_*` ID সরাসরি COCO ID নয়। Official mapping ছাড়া নাম অনুমান করে labels বসানো হয়নি। Sources: https://cocodataset.org/ এবং https://github.com/yukezhu/visual7w-toolkit ।

COCO/Visual7W recovery status: {'COCO official archive checksum ও member CRC যাচাই করে local val2017 labels match করা হয়েছে; বিস্তারিত নিচে।' if coco else 'COCO archive এখনো সম্পূর্ণ verified হয়নি; কোনো partial .part file-কে annotation হিসেবে ধরা হয়নি। GCP endpoint 404, S3 endpoint HTTP 200 কিন্তু download ধীর/অসম্পূর্ণ; Visual7W official Stanford endpoint timeout, Visual Genome mapping endpoint 404।'}

## Training-এর জন্য বাস্তব labeled coverage

এই মুহূর্তে official benchmark schema অনুযায়ী labeled candidate **{eligible:,}**; final reviewed split এখনো নেই। {'COCO-এর '+str(coco['local_images_matched'])+'টি image মিলে গেছে; '+str(coco['images_with_person_crowd_regions'])+'টিতে person crowd regions আছে। Crowd box-কে একজন ধরা হয়নি।' if coco else 'Verified exhaustive total-person labels এখনো ০।'}

{'এই ৪,৭৭৩টি candidate-এর ২,৩০৭টিতে official person count ০, ২,৪৬৬টিতে অন্তত একজন annotated person। এগুলো model predictions নয়। Source annotation policy বনাম আমাদের operational policy, perceptual/source linkage ও image-level licensing review বাকি। কমপক্ষে ৮,০০০ train label-এর তুলনায় সর্বোচ্চ candidate pool-ও ৩,২২৭ কম; ১০,০০০ total target-এর তুলনায় কম ৫,২২৭।' if coco else ''}

বর্তমান actual train/validation/test = **০ / ০ / ০**। অন্তত ৮,০০০ unique eligible TRAINING image প্রয়োজন; ৮০/১০/১০-এর জন্য মোট অন্তত ১০,০০০ eligible unique image প্রয়োজন। ঠিক ১০,০০০ eligible image হলে প্রস্তাব ৮,০০০ / ১,০০০ / ১,০০০। আরও eligible data পাওয়া গেলে বাড়াতে হবে। এই সংখ্যাগুলো target, executed split নয়।

শুধু ৫,০০০ val2017 image-এর সব labels পেলেও minimum training requirement পূরণ হয় না। Unlabeled images-কে zero-person ধরা হয়নি। Model predictions বানিয়ে ground truth বা performance দেখানো হয়নি।

## Preview ও সীমাবদ্ধতা

১২টি actual local image-এর reproducible preview, ৩টি actual SWiG annotation overlay এবং recovered labels থাকলে ৮টি COCO box preview সংরক্ষিত। COCO previews-এ source-label count ০/১/২/৪/৮/১২/১৩ এবং একটি excluded crowd image আছে। Group, occlusion ও low-light examples দেখা হয়েছে; semantic mistakes সব image-এ exhaustive human review করা হয়নি। Count distribution recovered COCO labels-এর জন্য CSV-তে আছে; পুরো unlabeled dataset-এর count/density/occlusion/lighting distributions জানা যায় না। Human crowd triage ও scene tags annotation workflow-এর অংশ।

Perceptual/source linkage review এখনো বাকি; near duplicates বা COCO/Visual7W-এর same-source photo split-এর দুই পাশে রাখা যাবে না। Pretrained detector/VLM-এর সঙ্গে COCO overlap থাকলে random split generalization প্রমাণ করবে না। Source-level project/software license মানেই সব image-এর ব্যবহারযোগ্যতার license নয়; official image-level license metadata review করতে হবে।

## Compute-এর observed অবস্থা

- Python 3.12.14; Pillow 13.0.0; PyTorch ও Ultralytics installed নয়।
- Physical RAM {s['environment']['physical_ram_bytes_observed']/2**30:.2f} GiB; logical CPU count ৬; observed free disk প্রায় {s['environment']['disk_free_bytes']/2**30:.1f} GiB।
- `nvidia-smi` পাওয়া যায়নি; Win32_VideoController enumeration খালি। ব্যবহারযোগ্য CUDA GPU/VRAM যাচাই হয়নি; GPU নেই এমন চূড়ান্ত hardware দাবি নয়।
- Connected Colab runtime নেই। Higgsfield live GPU query-তে ০ live box ও ০ unfinished GPU job। নতুন paid GPU rent করা হয়নি।
- কোনো local image Google Drive বা অন্য cloud-এ upload করা হয়নি। Training, final test, checkpoint ও model inference app **NOT RUN / NOT CREATED**।

## পরবর্তী বাস্তব কাজ

১. Compatible official exhaustive labels + verified ID mapping পাওয়া, অথবা human annotation/review।
২. `annotation_review_queue.csv`-এ ১২,০০০ candidate; প্রতিটির status NOT_ANNOTATED। Annotation/review policy `report/annotation_workflow_BN.md`-এ। Candidate queue = ground truth নয়।
৩. অন্তত ১০,০০০ eligible unique image পেলে grouping, label validation ও split; তারপর GPU runtime/config freeze, baseline ও detector training।
৪. Genuine checkpoint ও actual held-out predictions ছাড়া final report-এর model Results/Discussion বা functional counting app সম্পন্ন বলা হবে না।

Audit consistency verification: `verification.json`। এটি model validation metric নয়।
'''
(out/'dataset_audit_report_BN.md').write_text(report,encoding='utf-8')
print('Updated Bangla audit report from current execution artifacts.')
