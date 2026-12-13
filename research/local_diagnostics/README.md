# Workspace diagnostics and classifier training

These scripts record the original local experiments. Run them from the directory
containing the `Person_Counting_Research` and `Person_Counting_Vercel` folders,
using the research Python environment. The image diagnostics also expect the
original `images_512` or `val2017` directories and local model checkpoints.

`train_gender_model.py` downloads the GenderClassify training and validation
images and fine-tunes the local classifier checkpoint. Running it replaces the
local classifier checkpoints and deployment metadata. The recorded run is
summarized in [the training CSV](../../verification/ieee-paper/gender_training.csv).
