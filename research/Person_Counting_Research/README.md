# Person Counting Research — label recovery ও actual model execution

বর্তমান কাজের নির্দেশনা `README_TRAINING_BN.md`-এ। Official annotation recovery শেষে ২৫,৯৪৯টি unique labeled image প্রস্তুত: training ২১,১৮৪, validation ২,৩৮৩ এবং test ২,৩৮২। Pretrained YOLO11n-এর পূর্ণ validation বাস্তবে সম্পন্ন। CPU fine-tuning-এর বর্তমান অবস্থা জানতে নিচের command চালান; training শেষ হয়েছে কি না persisted log থেকেই জানাবে। Original images অপরিবর্তিত।

**সর্বশেষ actual ফল:** ২১,১৮৪টি image দিয়ে ১ epoch CPU fine-tuning, পূর্ণ validation/test এবং fine-tuned checkpoint-এর app verification সম্পন্ন। Test exact-count accuracy: pretrained ৭৬.৮৩%, fine-tuned pilot ৬৮.০৫%; MAE যথাক্রমে ০.৪৬৯৮ ও ০.৭১৫৪। এই pilot উন্নতি করেনি। পুরো ফল `report/ACTUAL_RESULTS_BN.md`, editable research report ও PDF-এ; raw metrics `results/experiments/final_test_*/metrics.json`-এ। Full GPU tuning এবং Direct VLM/Hybrid এখনো NOT RUN।

**২৩ নভেম্বর detail update:** একই ২,৩৮৩ validation ছবি দিয়ে pretrained YOLO11s 640 ও 1024 inference বাস্তবে চালানো হয়েছে। Saved detections-এ 24টি fixed merge policy তুলনা করে multi-scale policy বাছাই হয়েছে: PyTorch validation exact count 78.72%, MAE 0.3550। Small-person recall 46.98% থেকে 53.13%। এটি নতুন weight training নয়; browser-এর accuracy-ও নয়। আলাদা 32-image difficult browser diagnostic-এ MAE সামান্য কমলেও exact accuracy কমেছে। `results/browser_detail_v3.json`, `results/detail_comparison_v3.json` এবং `configs/deployment_selection_v3.json`-এ প্রকৃত ফল আছে। Native ONNX ফল তৈরি হলে `results/deployment_onnx_comparison_v3.json`-এ পাওয়া যাবে।

Web app-এর Male/Female fields শুধু consented self-reported records যোগ করে; ছবি থেকে gender identity অনুমান করে না। উপযুক্ত labels না থাকলে `—` থাকে। Local dataset আবার audit করার প্রয়োজন নেই।

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/check_execution.py
```

`configs/stage_status.json` ও `results/implementation_status.json` এই command দিয়ে refresh হয়। Colab notebook বানানো বা intermediate checkpoint থাকা completed fine-tuning-এর প্রমাণ নয়। কোনো image cloud বা Google Drive-এ upload করা হয়নি।

নিচের অংশটি **আগের audit stage-এর পুনরুৎপাদন বিবরণ**। নতুন prepared dataset ব্যবহার করতে audit আবার চালানোর প্রয়োজন নেই। পুরোনো finalization script দিয়ে নতুন split/label metadata overwrite করবেন না।

## বাস্তবে সম্পন্ন

- Master Instruction এবং দুই PDF-এর সব পৃষ্ঠা পড়া ও extract/render।
- সব 178,402 local JPG-এর inventory, full decode, SHA-256, decoded-pixel hashes এবং dHash candidate screening।
- Malformed EXIF-এ আটকে যাওয়া ৩টি image pixels উদ্ধার; ১টি unreadable।
- Official SWiG annotations download, সব 126,102 filename match, partial-role boxes-এর validity ও dimension matching পরীক্ষা। এগুলো exhaustive person-count labels নয়।
- 12,000 image-এর human annotation review queue; কোনো ground truth বানানো হয়নি।
- Original image ও actual partial annotation previews; audit consistency verification।

COCO download/recovery status সর্বশেষ audit report-এ দেখুন। `.part` কখনো completed download নয়।

আগের audit-এর recovered COCO coverage ছিল ৫,০০০ matching local image এবং ৪,৭৭৩ labeled candidate। পরবর্তী Visual7W recovery-তে সেই সীমা অতিক্রম করেছে; বর্তমান সংখ্যা উপরে এবং `results/dataset/preparation_summary.json`-এ। Official COCO 2014/2017 cross-check, source-ID mapping, duplicates/crowd exclusion ও working-copy checksum যাচাই সম্পন্ন।

## Beginner-friendly পুনরুৎপাদন

Project-এর parent `CC Dataset` directory-তে terminal খুলুন। নিজের Python 3.12 environment-এ:

```powershell
python -m pip install -r Person_Counting_Research/requirements-audit.txt
python Person_Counting_Research/src/read_sources.py
python Person_Counting_Research/src/audit_dataset.py --root . --workers 8
```

এই PC-তে `python` command বর্তমানে Microsoft Store alias-এ গিয়ে কাজ করেনি। Audit বাস্তবে bundled Python দিয়ে চালানো হয়েছে। একই installed runtime থাকলে PowerShell-এ:

```powershell
$researchPython = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1116-1220-0_26.1116.1220.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
& $researchPython Person_Counting_Research/src/audit_dataset.py --root . --workers 8
```

অন্য machine-এ নিজের installed Python 3.12 path ব্যবহার করুন; runtime version update হলে উপরের bundled path বদলাতে পারে।

এই command fresh **image-only** source folder audit করে। নতুন source annotation/archive পাওয়া গেলে script ইচ্ছাকৃতভাবে থামে, যাতে সেটি silently ignore না হয়। Imported public metadata `Person_Counting_Research/results/public_metadata`-তে থাকে; source scan থেকে generated project বাদ রাখা হয়।

Official SWiG source files download করতে (TLS যাচাই চালু):

```powershell
python Person_Counting_Research/src/download_public_metadata.py --url https://raw.githubusercontent.com/allenai/swig/master/SWiG_jsons/train.json --name swig_train.json
python Person_Counting_Research/src/download_public_metadata.py --url https://raw.githubusercontent.com/allenai/swig/master/SWiG_jsons/dev.json --name swig_dev.json
python Person_Counting_Research/src/download_public_metadata.py --url https://raw.githubusercontent.com/allenai/swig/master/SWiG_jsons/test.json --name swig_test.json
python Person_Counting_Research/src/finalize_audit.py
python Person_Counting_Research/src/prepare_annotation_queue.py
python Person_Counting_Research/src/make_previews.py
python Person_Counting_Research/src/make_label_previews.py
python Person_Counting_Research/src/verify_audit.py
python Person_Counting_Research/src/write_audit_report.py
```

একবার COCO recovery CSV-তে যুক্ত হলে `finalize_audit.py` দিয়ে সেটি আবার overwrite করার আগে report backup করুন; documented order-এ fresh audit থেকে কাজ করুন। COCO recovery script শুধু fully downloaded official archive-এর size, official S3 ETag/MD5 ও JSON-member CRC যাচাই পাস হলে labels ব্যবহার করে। Training-related metrics কোনো script এখানে তৈরি করে না।

COCO recovery পুনরায় চালালে SWiG finalization-এর পরে এবং verification/report-এর আগে চালান:

```powershell
python Person_Counting_Research/src/recover_coco_labels.py
python Person_Counting_Research/src/make_coco_previews.py
```

এরপর `prepare_annotation_queue.py`, `verify_audit.py` এবং `write_audit_report.py` চালান। COCO labels-সহ নতুন final report হবে। `finalize_audit.py`-কে এই order-এর পরে চালাবেন না।

Audit environment: Python 3.12.14, Windows 11; package versions requirements-এ। অন্য Python/Pillow decoder-এ ফল সামান্য বদলালে environment log-সহ রিপোর্ট করুন।

## গুরুত্বপূর্ণ files

- `results/dataset_audit.csv`: প্রতি image-এর path, dimensions, decode, hashes, recovered annotation ও eligibility।
- `results/audit_summary.json`: numeric summary ও সীমাবদ্ধতা।
- `results/file_inventory.csv`: source file inventory।
- `results/duplicate_members.csv`, `perceptual_candidates.csv`: exact/pixel duplicate evidence ও human-review candidates।
- `results/swig_annotation_issues.json`: invalid role boxes এবং dimension mismatches।
- `results/annotation_review_queue.csv`: unannotated candidate list; NOT training labels।
- `report/research_design_BN.md`: literature synthesis ও A/B/C experiment hypotheses; experiments NOT RUN।
- `report/annotation_workflow_BN.md`: exhaustive person labels ও independent review procedure।

## Audit-এর পরের actual implementation

`src/train_detector.py`, `src/run_detector.py`, `src/select_and_test.py` এবং `app/app.py` বাস্তব checkpoint ব্যবহার করে। প্রতিটি run-এর status ও ফল `results/experiments/<run>/`-এ। চলমান/অসম্পূর্ণ run-এর ফল completed result হিসেবে ব্যবহার করা হয় না। Latest instructions, GPU limitation ও runnable commands `README_TRAINING_BN.md`-এ দেখুন।

Minimum ৮,০০০ training image-এর শর্ত পূরণ হয়েছে; বাস্তবে ২১,১৮৪টি ব্যবহার করা হচ্ছে। Full GPU tuning ও Direct VLM/Hybrid experiment-এর জন্য CUDA runtime এখনও প্রয়োজন।
