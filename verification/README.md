# What these checks mean

These files summarize executed work. Private source photos and full prediction
archives remain in the local research directory. No new weight training is
claimed for the multi-scale update.

| File | What actually ran | Limit |
|---|---|---|
| deployment_selection.json | Confidence search on actual PyTorch validation predictions and a fixed multi-scale policy selection | Validation selection, not a new independent test |
| multiscale-comparison.json | 24 fixed merge policies on saved real 640/1024 detections for 2,383 validation images | Does not run browser image preprocessing |
| detail-comparison.json | Official-box matching and small/tiny recall for the PyTorch pipelines | Custom size definition, not official COCO size bins |
| deployment-onnx-comparison.json | Real native ONNX inference at both sizes on all 2,383 validation images, followed by matched-box analysis | OpenCV/PIL/native CPU can differ from canvas/WASM |
| browser-detail-evaluation.json | Actual browser inference, old and new policies, on 32 predefined difficult validation photos | Small diagnostic subset; mixed results; not representative accuracy |
| crop-pilot.json | Real full-image plus overlapping-crop experiment on 128 stratified validation photos | Exploratory; this crop pipeline was not deployed |
| fusion-parity.json | Historical Python and JavaScript merge counts on 2,383 pairs of saved detections | Applies to the archived merge rule |
| ieee-paper/fusion_replay.json | Current JavaScript merge replayed on the same saved native ONNX detections | Measures merge behavior with fixed inputs |
| browser.json | Real positive/negative inference, downloads, mobile layout, repeatability, Zoom and self-report import/reset | Functional checks, not an accuracy benchmark |
| gradio.json | Real localhost API inference using the recorded checkpoint | Two functional examples only |
| resource-check.json | Current PyTorch CUDA availability check | Describes this execution environment |
| split_targets.json | Current verified split sizes and requested 4,000-image holdout deficits | No extra labels or test images were invented |

The self-report UI test uses explicitly synthetic records on a generated blank
image. It checks software behavior; it supplies no real gender labels and no
gender-classification accuracy. This check predates the appearance classifier.
The IEEE paper evidence includes the classifier training log. Its validation
accuracy measures agreement with GenderClassify labels.

Fusion mAP was not recomputed. Do not copy a single-scale model's AP values into
the fusion results. Historical final-test results stay in the research report;
no new final test was used to choose this update.
