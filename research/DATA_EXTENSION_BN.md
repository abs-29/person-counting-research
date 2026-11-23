# ৪০০০ validation এবং ৪০০০ test প্রস্তুত করা

বর্তমান verified split: training ২১,১৮৪, validation ২,৩৮৩, test ২,৩৮২। মোট ২৫,৯৪৯। আপনার target-এর জন্য মোট ২৯,১৮৪টি unique labeled image লাগে। ঘাটতি **৩,২৩৫**: validation-এ ১,৬১৭, test-এ ১,৬১৮। শুধু training ২১,০০০ ধরলেও আরও ৩,০৫১টি লাগে।

আগের training ছবি test-এ নেওয়া যাবে না। এতে model আগে দেখা ছবিতেই পরীক্ষা দেবে। Split বদলানো হয়নি। একই source photo-র অন্য resize বা near duplicate-ও নতুন test নয়।

Local folder-এ থাকা non-COCO ছবির জন্য উপযুক্ত exhaustive official person annotations পাওয়া গেলে সেগুলো যাচাই করা যায়। না থাকলে CVAT বা Label Studio-তে local images দিয়ে manual review করুন। Drive-এ একই dataset upload করার দরকার নেই।

1. নতুন candidate ছবির source ID ও SHA-256 লিখুন। সব পুরোনো split-এর source ID, exact/pixel hash ও duplicate group-এর সঙ্গে মিলিয়ে overlap বাদ দিন।
2. প্রতিটি ছবির দৃশ্যমান মানুষকে tight bounding box দিন। Model-এর প্রস্তাব থাকলে তা শুধু suggestion; reviewer প্রতিটি box এবং missed person পরীক্ষা করবেন।
3. দ্বিতীয় reviewer সম্পূর্ণ image দেখে independent count ও boxes যাচাই করবেন। মতভেদ থাকলে resolve করে দুই reviewer-এর review record রাখুন। Label-এর সত্যতা script নিজে নিশ্চিত করতে পারে না।
4. মানুষ নেই এমন photo-তেও reviewer-এর verified zero-count থাকতে হবে। Missing label file-কে zero ধরে নেবেন না।
5. Exact count বোঝা যায় না এমন crowd, অস্পষ্ট crop বা unresolvable scene exact-count set থেকে বাদ দিন।
6. Coordinates finite, positive width/height এবং image bounds-এর ভেতরে কি না পরীক্ষা করুন। ID, count, boxes ও review status সংরক্ষণ করুন।
7. একই duplicate group একই split-এ রাখুন। কমপক্ষে ১,৬১৭টি নতুন validation ও ১,৬১৮টি নতুন test image নিন। নতুন test model selection-এর সময় খোলা যাবে না।
8. এরপর working YOLO labels/manifests তৈরি করে full duplicate/overlap checks চালান। নতুন split-এর hash freeze করে পরবর্তী training শুরু করুন।

Consented self-reported gender records থাকলে আলাদা metadata হিসেবে রাখতে হয়; person boxes থেকে gender জানা যায় না। Appearance দেখে তৈরি guessed labels verified identity ground truth নয়। এই project কোনো visual gender-identity classifier সরবরাহ করে না।

এই workflow তৈরি হয়েছে; নতুন ৩,২৩৫টি image-এর human annotation এখনো হয়নি। Current target status `verification/split_targets.json`-এ আছে।

সব labels প্রস্তুত ও CUDA GPU থাকলে research directory থেকে একটি নতুন run:

```sh
python src/train_detector.py --experiment yolo11s_gpu_640_v2 --weights model/yolo11s.pt --epochs 50 --imgsz 640 --batch 8 --lr0 0.0005 --require-eval-images 4000
```

এই command বর্তমান ২,৩৮৩/২,৩৮২ split-এ training শুরু করবে না। এটি guard, training result নয়। Existing CPU run-এর logs/checkpoints আলাদা নামে অক্ষত আছে।
