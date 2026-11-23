# মানুষের সংখ্যা গণনা: বাস্তব training ও evaluation

সব command চালানোর আগে PowerShell-এ এই directory খুলুন:

```powershell
Set-Location -LiteralPath 'C:\Users\abubo\Downloads\CC Dataset'
```

এই PC-র প্রস্তুত Python হলো `Person_Counting_Research\.venv\Scripts\python.exe`। অন্য PC-তে Python 3.12 দিয়ে venv তৈরি করে `requirements-training.txt` install করতে হবে। Windows-এ Microsoft Visual C++ runtime প্রয়োজন হতে পারে; বর্তমান portable Python-এর জন্য `runtime_support.py` বিদ্যমান bundled DLL directory ব্যবহার করে। System security setting পরিবর্তন করা হয়নি।

অন্য CPU-only PC-তে প্রথমে `torch==2.9.0` ও `torchvision==0.24.0`-এর CPU wheels `https://download.pytorch.org/whl/cpu` index থেকে install করুন, তারপর training requirements। Colab GPU runtime-এর নিজস্ব CUDA-compatible PyTorch ব্যবহার করে; সেখানে CPU wheel install করবেন না। সম্পূর্ণ local package list `requirements-lock-local.txt`-এ আছে।

## প্রস্তুত dataset

Official COCO annotations ও verified Visual Genome mapping থেকে ২৫,৯৪৯টি unique local image-এর labels প্রস্তুত। Training **২১,১৮৪**, validation **২,৩৮৩**, test **২,৩৮২**। Training-এ ১১,২২৭টি person-positive image; বাকি official negative example। সব training image ব্যবহার করা হয়।

- Manifests: `results/dataset/train.json`, `validation.json`, `test.json`।
- Working images: `data_yolo/images/<split>/coco_XXXXXXXXXXXX.jpg`।
- Person-only boxes: `data_yolo/labels/<split>/coco_XXXXXXXXXXXX.txt`। Empty label file official zero-person example বোঝায়।
- Config: `configs/person_dataset.yaml`। Original source images বদলানো হয়নি।
- Crowd regions, invalid boxes এবং ambiguous aspect-ratio matches বাদ। Source ID ও duplicate groups আলাদা split-এ যায়নি।
- Labels benchmark annotation-defined ground truth; কোনো automated prediction ground truth করা হয়নি। Source IDs/dimensions ও local alias comparison mapping সমর্থন করে; প্রত্যেক remote photo-র official checksum পাওয়া যায়নি।

## কী বাস্তবে execute হয়েছে দেখুন

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/check_execution.py
```

`COMPLETED` status, `results.csv`, best/last checkpoint এবং saved checkpoint reload check-সহ run হলেই fine-tuning completed। Mid-epoch `weights/intermediate.pt` কেবল warm start, completed epoch নয়। `cpu_pilot_320` পুরোনো interrupted attempt; `cpu_pilot_320_restart` বর্তমান run।

Ultralytics শেষ saved checkpoint আবার validate করতে পারে। তাই একই epoch number-এর দ্বিতীয় validation event নতুন training epoch নয়। `results.csv`-এর epoch rows এবং configured epoch count দিয়ে আসল training duration দেখুন।

এই PC-তে AMD Ryzen 5 4500U CPU এবং integrated AMD graphics আছে; CUDA GPU নেই। তাই local run এক epoch, image size 320, batch 16, প্রথম 10 layer frozen, AdamW lr0 0.001। এটি সীমিত execution pilot, converged model বা full tuning নয়। GPU ৫০-epoch experiments এবং Direct VLM/Hybrid evaluation **NOT RUN** যতক্ষণ তাদের actual logs না আসে।

## Local training command

বর্তমান run চললে একই command আবার চালাবেন না। নতুন নাম দিয়ে একই reproducible setting চালানো যায়:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe -u Person_Counting_Research/src/train_detector.py --experiment cpu_person_new --epochs 1 --imgsz 320 --batch 16 --freeze 10 --threads 4 --allow-cpu
```

শেষ complete epoch-এর `last.pt` দিয়ে resume করতে original experiment name ও `--resume` দিন। এক epoch-এর completed checkpoint-কে ৫০ epoch trained বলা যাবে না। Runtime মাঝপথে বন্ধ হলে intermediate weights দিয়ে **নতুন পূর্ণ epoch** শুরু করা যায়; optimizer state restore হয় না:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/train_detector.py --experiment cpu_person_warm_start --epochs 1 --imgsz 320 --batch 16 --freeze 10 --threads 4 --allow-cpu --warm-start results/experiments/cpu_pilot_320_restart/weights/intermediate.pt
```

## Validation, selection ও final test

Pretrained validation run: `pretrained_person_validation`। ভুল class-collapse করা historical `pretrained_validation` run invalid এবং বাদ। Fine-tuned checkpoint তৈরি হওয়ার পর একই 640-pixel inference setting-এ validation:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/run_detector.py --weights model/cpu_pilot_best.pt --name cpu_pilot_validation --device cpu
```

শুধু validation-এ confidence 0.15/0.25/0.35/0.50 search হয়। তারপর configuration freeze করে প্রতি model-এর test inference একবার:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/select_and_test.py --runs pretrained_person_validation cpu_pilot_validation --execute-test --device cpu
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/export_selected.py
```

Completed final test পুনরায় শুরু করা script আটকায়। Test দেখে training বা threshold বদলাবেন না। নতুন GPU research phase শুরু করলে আগের দেখা test-কে pristine unseen test দাবি করা যাবে না; নতুন external holdout উত্তম।

Exact-count accuracy, MAE, RMSE, signed bias এবং confidence-specific precision/recall সংরক্ষিত হয়। mAP50 এবং mAP50:95 আলাদা detection metrics। COCO-pretrained model-এর original training images test-এ রাখা হয়নি; upstream COCO validation exposure সম্পূর্ণ বাদ দেওয়ার দাবি নেই।

## Local web app

Actual CPU fine-tuned checkpoint দিয়ে app চালাতে:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/app/app.py --checkpoint model/cpu_pilot_best.pt
```

Browser-এ `http://127.0.0.1:7860` খুলুন, ছবি upload করে “মানুষ গণনা করুন” চাপুন। Boxes, total count, processing time ও PNG/CSV/JSON download পাবেন। Checkpoint অনুপস্থিত থাকলে আগে training শেষ হতে হবে। App-এর count model estimate; crowded scene-এ ভুল হতে পারে। Public sharing বন্ধ।

`--checkpoint` ছাড়া app প্রথমে `model/fine_tuned_best.pt` নেয়—এটি validation-এ সবচেয়ে ভালো actual fine-tuned candidate। সেটি export না হলে available `cpu_pilot_best.pt` ব্যবহার করে। সব candidate-এর মধ্যে pretrained baseline ভালো হলে `model/best.pt` pretrained থাকবে; `model/model_provenance.json` দুইটির পরিচয় স্পষ্ট করে। সেই selected baseline দেখতে `--checkpoint model/best.pt` দিন। App banner checkpoint-এর আসল পরিচয় দেখায়।

## Google Colab: GPU-তে পূর্ণ training

Local portable package বানাতে:

```powershell
& .\Person_Counting_Research\.venv\Scripts\python.exe Person_Counting_Research/src/package_for_colab.py --include-images
```

`CC Dataset\Person_Counting_Colab_Data.zip` এবং `notebooks/train_and_evaluate.ipynb` পাবেন। Notebook নিজে Colab-এ খুলে GPU runtime নির্বাচন করুন। Upload cell-এ local ZIP নির্বাচন করলে সরাসরি runtime-এ যাবে; Google Drive-এ আবার image dataset রাখতে হবে না। এখন পর্যন্ত কোনো upload করা হয়নি এবং connected Colab kernel পাওয়া যায়নি।

Notebook checksums/splits পরীক্ষা করে pretrained baseline, দুই GPU configuration, validation selection এবং final test চালায়। GPU memory কম হলে batch কমিয়ে **training শুরুর আগে** নতুন configuration record করুন। Runtime ephemeral: best/last checkpoint ও logs download করুন। Already-authorized persistent folder থাকলে `PERSON_COUNTING_CHECKPOINT_BACKUP` ব্যবহার করা যায়; automatic Drive mount নেই।

Direct LLaVA ও detector-assisted Hybrid comparison-এর optional cell আছে। এটি অতিরিক্ত GPU memory/model download নেয়। Default ৬৪-image validation pilot-কে full-test result বলা যাবে না। Code প্রস্তুত থাকাকে execution ধরা হয় না।

## ফল ও report

প্রতি experiment: `results/experiments/<name>/metrics.json`, `predictions.json`, `count_predictions.csv`। Training loss: `results.csv`, `training_execution.json`, `batch_progress.jsonl`। Checkpoint hash সংরক্ষিত।

`src/make_result_figures.py` actual metrics থেকে tables/plots তৈরি করে। `src/create_research_report.py` DOCX তৈরি করে; PDF তৈরির পর visual QA করতে হয়। `src/package_results.py` code, checkpoints, report ও actual results নিয়ে `Person_Counting_Executed_Results.zip` তৈরি করে। Source images results ZIP-এ নেই।

Report dependencies `requirements-report.txt`-এ; optional GPU VLM dependencies `requirements-vlm.txt`-এ। DOCX generator references নেওয়ার জন্য project-এর parent folder-এ মূল `Literature_Review_VLM_Person_Counting.pdf` ব্যবহার করে। বর্তমান PC-তে document authoring bundled Python দিয়ে করা হয়েছে। Report regenerate-এর আগে figures ও paired comparison script চালান; নতুন model inference দরকার হয় না, saved predictions-ই যথেষ্ট।
