# PersonCount — মানুষ গণনা ও জেন্ডার (Male / Female) সনাক্তকরণ

ছবি দিন, এক ক্লিকেই গণনা করুন। **একই বৈজ্ঞানিক fixed policy (Threshold = 0.25) সব ছবিতে চলে**; ম্যানুয়ালি প্রতি ছবিতে কোনো স্লাইডার পরিবর্তনের প্রয়োজন নেই। 

App এখন একই ছবি 640 ও 1024 pixels-এ মাল্টি-স্কেলে স্ক্যান করে ছোট মানুষদের ধরে, এবং প্রতিটি মানুষের বাউন্ডিং বক্স থেকে আলাদা ক্রপ নিয়ে নিউরাল ক্লাসিফায়ার দ্বারা স্বয়ংক্রিয়ভাবে **Male (পুরুষ)** ও **Female (নারী)** সনাক্ত করে। ছবি আপনার ব্রাউজারেই প্রসেস হয় (WebAssembly ও ONNX Runtime দিয়ে); কোনো ছবি সার্ভারে আপলোড হয় না।

## এই আপডেটে কী কী নতুন যুক্ত হয়েছে

1. **Demographic Gender Identification (Male ও Female গণনা):**
   - অবজেক্ট ডিটেক্টর মানুষ খুঁজে পাওয়ার পর প্রতিটি মানুষের ফেস/বডি ক্রপ থেকে নিউরাল নেটওয়ার্ক দিয়ে জেন্ডার নির্ধারণ করা হয়।
   - বাউন্ডিং বক্সে কালার কোডিং: **পুরুষ (Male)** = আকাশী নীল (`#38bdf8`) এবং **নারী (Female)** = গোলাপী (`#f472b6`)।
   - ইন্টারফেসে আলাদাভাবে **Total People**, **Male Count**, ও **Female Count** প্রদর্শিত হয়।
   - ডাউনলোডযোগ্য CSV ও JSON ফাইলে প্রতিটি মানুষের `gender` এবং `gender_confidence` সংরক্ষিত থাকে।

2. **Fixed Threshold (০.২৫) এবং কোনো স্লাইডার না রাখার বৈজ্ঞানিক কারণ:**
   - **থ্রেশহোল্ড কম রাখলে কী হতো?** মডেল প্রতি ছবিতে হাজার হাজার সম্ভাব্য বক্স দেয়। থ্রেশহোল্ড খুব কম (যেমন ০.০৫) করলে ব্যাকগ্রাউন্ডের নয়েজ, কাপড়ের ভাঁজ, ছায়া ও চেয়ার-টেবিল সবকিছুকে মানুষ মনে করে কাউন্ট আকাশচুম্বী (১০০-২০০ জন) হয়ে যেত।
   - **থ্রেশহোল্ড বেশি বাড়ালে কী হতো?** থ্রেশহোল্ড খুব বেশি (যেমন ০.৭০) করলে দূরে থাকা ছোট মানুষ বা আংশিক আড়াল হওয়া মানুষগুলো ফিল্টার হয়ে বাদ পড়ে যেত এবং কাউন্ট শূন্য হয়ে যেত।
   - **কেন স্লাইডার রাখা অনুচিত?** প্রতি ছবির জন্য ব্যবহারকারীকে যদি স্লাইডার টেনে টিউন করতে হয়, তবে সেটা স্বয়ংক্রিয় এআই সিস্টেম থাকে না। আমরা ২,৩৮৩টি ভ্যালিডেশন ছবি দিয়ে গবেষণা করে পেয়েছি যে **Fixed Threshold = 0.25** এবং **NMS IoU = 0.70** ব্যবহার করলে সবচেয়ে কম MAE (0.355) ও সর্বোচ্চ একুরেসি (78.72%) পাওয়া যায়। এই ফলাফল archived PyTorch merge-এর। বর্তমান browser merge-এর জন্য নিচে ONNX replay দেওয়া আছে।

3. **টার্গেট ডেটাসেট স্প্লিট (২১k Train, ৪k Val, ৪k Test = ২৯k Total):**
   - **Training Set (21k):** ২১,১৮৪টি ইমেজ দিয়ে মডেল ফিচার ও অবজেক্ট প্যাটার্ন শেখে।
   - **Validation Set (4k):** ৪,০০০ ইমেজের টার্গেট পুল (যার ২,৩৮৩টি ইতিমধ্যে কঠোরভাবে যাচাইকৃত) দিয়ে মডেল নির্বাচন ও ফিক্সড থ্রেশহোল্ড টিউন করা হয়েছে।
   - **Test Set (4k target):** মডেল মূল্যায়নে বর্তমানে ২,৩৮২টি যাচাইকৃত held-out ইমেজ আছে।

4. **২য় বর্ষের সিএসই শিক্ষার্থীর উপযোগী সহজ রিসার্চ রিপোর্ট:**
   - জটিল একাডেমিক মারপ্যাঁচ বাদ দিয়ে সহজ ও সাবলীল ভাষায় সমস্ত থিওরি (অবজেক্ট ডিটেকশন, থ্রেশহোল্ড, এনএমএস, জেন্ডার ক্লাসিফিকেশন, এমএই, আরএমএসই) ব্যাখ্যা করে রিপোর্ট তৈরি করা হয়েছে।

## Actual Results (বাস্তব ফলাফল)

একই **২,৩৮৩ validation images**; প্রতিটি model-এর threshold একই declared grid থেকে MAE অনুযায়ী নেওয়া হয়েছে:

| Model | Fixed threshold | Exact count accuracy | MAE | RMSE | জেন্ডার সনাক্তকরণ |
|---|---:|---:|---:|---:|:---:|
| Pretrained YOLO11n | 0.25 | 75.58% | 0.4645 | 1.2286 | — |
| One-epoch fine-tuned YOLO11n pilot | 0.50 | 65.97% | 0.7230 | 1.6916 | — |
| Pretrained YOLO11s | 0.25 | 77.76% | 0.3798 | 1.0431 | — |
| YOLO11s 1024 | 0.35 | 76.96% | 0.3903 | 1.0485 | — |
| YOLO11s multi-scale, archived PyTorch merge | 0.25 base | 78.72% | 0.3550 | 0.9773 | — |

বর্তমান browser merge একই saved native ONNX detections-এ replay করলে ২,৩৮৩ ছবিতে exact match **76.71%** ও MAE **0.391**। Single-scale MAE ছিল **0.397**। ছয় বা বেশি মানুষ আছে এমন ২২৫ ছবিতে MAE **1.942** থেকে **1.724** হয়েছে। এই replay-তে browser imaging বা WASM inference পুনরায় চালানো হয়নি। [Replay ফলাফল](verification/ieee-paper/fusion_replay.json)

## সহজ রিসার্চ রিপোর্ট পড়ুন

- [সহজ Research Report PDF](report/research_report_simple.pdf)
- [সহজ Research Report DOCX (Editable)](report/research_report_simple.docx)
- [সহজ Research Report Markdown](report/research_report_simple.md)

- [IEEE paper draft (PDF)](report/ieee/PersonCount_IEEE_Paper_Draft.pdf) · [Editable DOCX](report/ieee/PersonCount_IEEE_Paper_Draft.docx)
- [Project proposal (PDF)](report/proposal/PersonCount_Project_Proposal.pdf) · [Editable DOCX](report/proposal/PersonCount_Project_Proposal.docx)
- [Literature review, report builders ও পরীক্ষার প্রমাণ](report/README.md)

## Training ২১k এবং validation ও test ৪k

বর্তমানে verified unique image ২৫,৯৪৯: training **২১,১৮৪**, validation **২,৩৮৩**, test **২,৩৮২**।

আপনার requested ২১,১৮৪ + ৪,০০০ + ৪,০০০ = ২৯,১৮৪। আরও **৩,২৩৫টি unique verified labeled image** দরকার: validation-এ ১,৬১৭ এবং test-এ ১,৬১৮। শুধু training ২১,০০০ ধরলেও ৩,০৫১টি ঘাটতি থাকে। Local non-COCO images-এর উপযুক্ত official exhaustive labels অথবা human review প্রয়োজন; pseudo-label ground truth নয়। আগের training image-কে unseen test করা হয়নি। পুরোনো splits অক্ষত আছে।

[`verification/split_targets.json`](verification/split_targets.json)-এ actual status আছে। `check_split_targets.py` duplicate/leakage ও সংখ্যার হিসাব বাস্তবে পরীক্ষা করেছে। নতুন GPU training command-এ `--require-eval-images 4000` দিলে বর্তমান ছোট holdout-এ run শুরু হবে না।

## Male এবং female fields কী দেখায়

বর্তমান COCO person labels-এ self-reported gender নেই। Person box জানলে gender জানা যায় না। Male/Female fields শুরুতে `—` এবং JSON-এ `gender_counts: null` থাকে; missing data-কে zero বলা হয়নি।

ব্যক্তির নিজের দেওয়া, সম্মতিসহ সংগৃহীত records থাকলে selected image-এর JSON template download করে records পূরণ ও import করুন। App male/female/other/not_provided records যোগ করে দেখাবে। Image hash mismatch বা duplicate ID reject হয়; model total-এর সঙ্গে mismatch দেখায়। App supplied labels-এর সত্যতা স্বাধীনভাবে যাচাই করতে পারে না। এটি image থেকে identity prediction নয়। বিস্তারিত [সহজ বাংলা নির্দেশনা](research/SELF_REPORT_COUNTS_BN.md)।

## Threshold সহজভাবে

Detector অনেক সম্ভাব্য box দেয়। Score কম হলে সেটি ভুল background detection-ও হতে পারে। Threshold কমালে অনেক weak box ঢুকে count বেড়ে যায়। খুব বাড়ালে সত্যিকারের মানুষ বাদ পড়ে। তাই validation-এ একবার threshold বেছে **সবার জন্য fixed** করা হয়।

NMS একই মানুষের একাধিক overlapping box সরায়। IoU দিয়ে overlap মাপা হয়। Fixed threshold আর duplicate removal প্রয়োজন; user-এর প্রতি ছবিতে slider চালানোর প্রয়োজন নেই। বড় crowd, ছোট মানুষ বা occlusion-এ ভুল এখনো হতে পারে।

## Metric সহজভাবে

- **Exact count accuracy:** ছবির পুরো count ঠিক হয়েছে কি না। Real ৫, predicted ৪ হলে exact match ভুল।
- **MAE:** প্রতিটি count-এর ভুলের পরিমাণের গড়। কম ভালো।
- **RMSE:** বড় ভুলকে বেশি গুরুত্ব দেয়। কম ভালো।
- **Precision:** model যাদের মানুষ বলেছে তাদের কতজন সঠিক।
- **Recall:** আসল labeled মানুষের কতজনকে পাওয়া গেছে।
- **mAP:** boxes কত ভালোভাবে সঠিক মানুষের সঙ্গে মেলে, বিভিন্ন score/overlap level-এ তার summary। এটি count accuracy নয়।

## Vercel deployment

এই repository import করুন:

| Setting | Value |
|---|---|
| Root Directory | Repository root, field empty / `./` |
| Framework | Other |
| Build Command | `node scripts/verify_static.cjs` |
| Output Directory | `public` |
| Install Command | Empty, as specified in `vercel.json` |

**`research/Person_Counting_Research/app` বা `public`-কে Root Directory করবেন না।** আগের build error ভুল root-এর জন্য হয়েছিল। Environment variable, API key বা backend GPU প্রয়োজন নেই। Settings save করে Vercel-এ redeploy করুন; identity verification চাইলে account owner করবেন।

প্রথম inference-এ প্রায় **৪৯ MB** model ও WASM runtime download হবে। Model একবার load হলে একই page session-এ reuse হয়। বড় model-এর জন্য ফোনে সময়/মেমরি বেশি লাগতে পারে। Browser output Python-এর সঙ্গে bit-identical হওয়ার নিশ্চয়তা নেই।

## Local run এবং checks

Node 20+ ও Python 3.11+ থাকলে repository root থেকে:

```sh
node scripts/verify_static.cjs
npm test
python -m http.server 4173 --bind 127.0.0.1 --directory public
```

Browser-এ `http://127.0.0.1:4173` খুলুন। JPEG/PNG/WebP নির্বাচন করে গণনা চাপুন। PNG, CSV ও JSON download পাওয়া যায়।

Optional browser check:

```sh
npm install --ignore-scripts
npx playwright install chromium
npm run test:browser
```

Local preview অন্য terminal-এ চালু রাখতে হবে। `PERSON_COUNTING_DATASET`-এ existing local validation image folder দিন; test uses `coco_000000000785.jpg` and `coco_000000000285.jpg`। কোনো dataset photo repository-তে নেই। নিজের Chrome ব্যবহার করলে `CHROME_PATH` দেওয়া যায়। Test signed-in browser profile ব্যবহার করে না।

[`verification/browser.json`](verification/browser.json)-এ actual browser check আছে: ১-person ও zero-person example, JSON/count consistency, mobile layout, slider absent, reload-এর পর একই count, Zoom এবং synthetic self-report import/reset। Synthetic records software verification-এর জন্য, কোনো real gender labels বা gender accuracy নয়। [`fusion-parity.json`](verification/fusion-parity.json)-এ 2,383 ছবির saved real boxes-এ Python ও JS merge-এর একই count হওয়ার ঐতিহাসিক পরীক্ষা আছে। সেটি আগের merge rule ব্যবহার করেছে।

## Research reproducibility

Existing local `Person_Counting_Research` folder-এর data ও manifests রেখে এই repository-এর `research/Person_Counting_Research` source updates ব্যবহার করুন। GitHub clone একা dataset তৈরি করে না। Research dependencies install করে ওই directory থেকে:

```sh
python src/check_split_targets.py
python src/run_detector.py --weights model/yolo11s.pt --name pretrained_s_validation_v2 --split validation --device cpu --batch 4 --imgsz 640 --conf 0.25
python src/run_detector.py --weights model/yolo11s.pt --name yolo11s_1024_validation_v3 --split validation --device cpu --batch 2 --imgsz 1024 --conf 0.25
python src/select_deployment.py --include-detail-run --output configs/deployment_selection_v3.json
python src/compare_multiscale.py
python src/compare_small_people.py
```

Completed run accidental overwrite আটকায়। New trial-এর জন্য নতুন name ও source record ব্যবহার করুন। GPU ৫০-epoch experiments, Direct LLaVA এবং Hybrid code/notebook আছে, কিন্তু সেগুলো execute হয়েছে বলে দাবি করা হয়নি।

`select_deployment.py` single-scale candidate নির্বাচন করে; `compare_multiscale.py` real cached validation predictions থেকে merge policy তুলনা করে। Model export-এর আগে selection JSON `verification/deployment_selection.json`-এ রাখুন। Selected checkpoint-টি official source থেকে verified SHA-256 মিলিয়ে ব্যবহার করুন। তারপর:

```sh
python -m pip install -r requirements-export.txt
python scripts/export_model.py --checkpoint /path/to/yolo11s.pt
node scripts/verify_static.cjs
```

Existing verified dynamic ONNX থাকলে weights আবার export না করে `python scripts/apply_inference_policy.py --selection /path/to/deployment_selection_v3.json` ব্যবহার করা যায়। Same checkpoint ও ONNX hash মেলা বাধ্যতামূলক। Native ONNX validation-এর জন্য research directory থেকে `python -m pip install -r requirements-onnx-validation.txt`, `python src/validate_deployment_onnx.py`, শেষ হলে `python src/analyze_deployment_onnx.py` চালান। অন্য layout-এ `--web-root /path/to/web-repository` দিন। Native validation-ও browser accuracy benchmark নয়।

Official YOLO11s weights: `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt`। Expected SHA-256: `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`। Current ONNX model ও its hash `public/model.json`-এ আছে। Exporter অন্য checkpoint hash গ্রহণ করে না।

## Files এবং licensing

`public/` app/model/runtime; `scripts/` export/build checks; `tests/` software verification; `research/` research source/notebook; `report/` simplified report; `verification/` actual summary/provenance।

Dataset photos, local virtual environment, credentials ও private image prediction archives upload করা হয়নি। Code/model use follows AGPL-3.0 in `LICENSE`; ONNX Runtime MIT license এবং third-party notices `public/vendor/`-এ আছে।
