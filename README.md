# ProtoPNeXt + Proto-RSet

This repository is the original ProtoPNeXt [[1]](#credits), to which I added tools for checking where a trained ProtoPNet's [[2]](#credits) prototypes look, using IAIA-BL's activation precision [[3]](#credits), and for editing the model afterwards without retraining, with Proto-RSet [[4]](#credits). The original ProtoPNeXt README is kept, unchanged, [at the end of this file](#protopnext).

The additions are by me. 

## Credits

This work builds directly on the following papers, and on their authors' code.

1. **ProtoPNeXt**, the framework this repository extends: Frank Willard, Luke Moffett, Emmanuel Mokel, Jon Donnelly, Stark Guo, Julia Yang, Giyoung Kim, Alina Jade Barnett, Cynthia Rudin. *This Looks Better than That: Better Interpretable Models with ProtoPNeXt.* arXiv:2406.14675, 2024. [arXiv](https://arxiv.org/abs/2406.14675)
2. **ProtoPNet**, the model: Chaofan Chen, Oscar Li, Chaofan Tao, Alina Jade Barnett, Jonathan Su, Cynthia Rudin. *This Looks Like That: Deep Learning for Interpretable Image Recognition.* NeurIPS, 2019. [arXiv](https://arxiv.org/abs/1806.10574)
3. **IAIA-BL**, the mammography data and lesion annotations, the fine-annotation loss, and activation precision: Alina Jade Barnett, Fides Regina Schwartz, Chaofan Tao, Chaofan Chen, Yinhao Ren, Joseph Y. Lo, Cynthia Rudin. *A case-based interpretable deep learning model for classification of mass lesions in digital mammography.* Nature Machine Intelligence 3, 1061–1070, 2021. [doi:10.1038/s42256-021-00423-x](https://doi.org/10.1038/s42256-021-00423-x), [arXiv](https://arxiv.org/abs/2103.12308)
4. **Proto-RSet**, the editing method: Jon Donnelly, Zhicheng Guo, Alina Jade Barnett, Hayden McTavish, Chaofan Chen, Cynthia Rudin. *Rashomon Sets for Prototypical-Part Networks: Editing Interpretable Models in Real-Time.* CVPR, 2025, pp. 4528–4538. [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Donnelly_Rashomon_Sets_for_Prototypical-Part_Networks_Editing_Interpretable_Models_in_Real-Time_CVPR_2025_paper.html), [arXiv](https://arxiv.org/abs/2503.01087)

Code:

- The ProtoPNeXt code is by the contributors listed in the original README's [Contributors](#contributors) section.
- `rashomon_sets/linear_rashomon_set.py` and `ellipsoid_tools.py` are copied unchanged from the authors' proto-rset code (commit `5e224c7`). `protorset_factory.py` is ported from it to ProtoPNeXt's APIs.

## What I added

There are three kinds of additions: code I wrote from scratch, code I rewrote from an earlier version, and code I copied and integrated into ProtoPNeXt.

### Written from scratch

| Addition | What it does | Where |
|---|---|---|
| **Figures** | Each class's prototypes with their weight and activation precision, and each image's decision. For an edit: each prototype's weight before and after, and how each image's activation changed. | `protopnet/visualization.py` (end of the file), `rashomon_sets/visualization.py` |
| **Visualization options** | New options in ProtoPNeXt's own functions: render only chosen prototypes, explain one chosen image, and rank prototypes by last-layer weight. These functions now also return the paths they save, and a crash in `local_analysis(run_proto_vis=True)` is fixed. | `protopnet/visualization.py` |
| **Notebook** | A complete edit: load a model, look at its prototypes, edit it, compare before and after. | `notebooks/protopnext-rset.ipynb` |

### Rewritten from an earlier version

A version of both was already in the IAIA-BL code [[3]](#credits). I rewrote them to work with ProtoPNeXt and Proto-RSet, and with 3-channel images.

| Addition | What it does | Where |
|---|---|---|
| **Activation precision** [[3]](#credits) | The share of each prototype's strongest activation that falls on the annotated region (for mammograms, the lesion). It is now a torchmetrics `Metric`, logged during ProtoPNeXt training when fine annotation is on, and used by the figures and the notebook's before/after comparison. | `protopnet/metrics.py`, `protopnet/train/metrics.py` |
| **IAIA-BL loaders** [[3]](#credits) | ProtoPNeXt datasets `iaiabl_fa` and `iaiabl_finer`: the mammograms as 3-channel images, with their lesion masks in each batch's `"fine_annotation"`, for fine-annotation training, activation precision and Proto-RSet. | `protopnet/datasets/iaiabl_fa.py`, `iaiabl_finer.py` |

### Copied and integrated

| Addition | What it does | Where |
|---|---|---|
| **Proto-RSet** [[4]](#credits) | Edits a trained ProtoPNet's last layer: remove a prototype, or require one to keep a minimum weight, while staying within a set of almost-as-accurate models (a Rashomon set), with no retraining. The Rashomon-set math is copied unchanged from proto-rset. The factory is ported to ProtoPNeXt's APIs. `prototype_ops.py` adds prototypes to a ProtoPNeXt model, replacing proto-rset's `add_additional_prototype`, which ProtoPNeXt doesn't have. | `rashomon_sets/` |
| **`--orthogonality-loss`** | ProtoPNeXt already has an orthogonality loss (`OrthogonalityLoss`, which pushes prototypes apart), but `train-protopnet` had no way to turn it on. This option passes its coefficient to the training loss. It is off unless given. | `protopnet/train_protopnet.py` |

Everything is additive. With these options off, ProtoPNeXt trains, scores and draws exactly as before.

## Setup

Tested with Python 3.10 and torch 1.13.1. ProtoPNeXt itself supports Python 3.8, but Proto-RSet's solver (cvxpy 1.6) needs Python 3.9 or later.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r env/requirements-frozen.txt --extra-index-url=https://download.pytorch.org/whl/cu117
pip install -e ".[rset]"
```

On a machine without an NVIDIA GPU, use `--extra-index-url=https://download.pytorch.org/whl/cpu` instead. `env/requirements-frozen.txt` pins Proto-RSet's packages too (cvxpy with the OSQP, Clarabel and SCS solvers). `pip install -e ".[rset]"` installs this repo, including the `rashomon_sets` package, so the notebook can import it from any folder.

To run the notebook, register the environment as a Jupyter kernel:

```sh
python -m ipykernel install --user --name protopnext-rset
```

Training also needs:

- **Weights & Biases**: run `wandb login`, or `export WANDB_MODE=offline` to keep the logs local.
- **Pretrained backbones**: they are downloaded to `.pretrained-models/`. Set `PPNXT_MODEL_DIR` to use another folder.

## IAIA-BL data

These loaders read the IAIA-BL mammograms and lesion annotations of Barnett et al. [[3]](#credits). The mammograms are not in this repo: they are private patient images. The loaders read the folder in `IAIABL_DIR` (or `data_path=` in Python) and never write to it. There are two dataset names.

**`iaiabl_fa`** has lesion-box masks:

```
<IAIABL_DIR>/
├── train/<class>/<id>.png             augmented training images
├── train_masks/<class>/<id>.png       their masks: 255 = outside the lesion, 0 = the lesion box
├── train_original/<class>/<id>.png    original images, for projection and Proto-RSet
├── validation/, validation_masks/     validation images and their masks
└── test_DONOTTOUCH/                   test images (add test_DONOTTOUCH_masks/ for activation precision)
```

**`iaiabl_finer`** is the same, plus finer margin masks: `train_finer/` with `train_finer_masks/`, and `test_finer/` with `test_finer_masks/`. Training mixes the two, so that about `IAIABL_FINER_FRACTION` of the samples are finer images. The default is 10/105, about 9.5%, because IAIA-BL [[3]](#credits) appended 10 finer images to each batch of 95.

Each training and validation batch has a `"fine_annotation"` mask (1 × H × W, 1 = outside the lesion). That is the key ProtoPNeXt's fine-annotation loss and activation precision both read, so activation precision works with any dataset whose batches have it.

## Train a ProtoPNet with fine annotation

```sh
export IAIABL_DIR=/path/to/Lo1136i_paper_finer_png
export PPNXT_ARTIFACT_DIR=/path/to/output
python -m protopnet train-protopnet --dataset iaiabl_finer --backbone vgg16 \
    --activation-function cosine --fa-func serial --fa-coef 0.00001 \
    --orthogonality-loss 0.01 --num-prototypes-per-class 10
```

- `--fa-coef` turns on IAIA-BL's fine-annotation loss [[3]](#credits) (`--fa-func serial`), which penalizes activation outside the lesion. With it, `activation_precision` appears in the per-epoch metrics. Leave it out to train without masks.
- `--orthogonality-loss` pushes a class's prototypes apart. It is off unless given. On IAIA-BL, without it the prototypes of a class collapsed onto a few training patches.
- `--verify` runs one iteration of every phase: a quick check that everything is set up.
- The best model is saved as `$PPNXT_ARTIFACT_DIR/runs/checkpoints/<run id>/<run id>_best.pth`, and overwritten whenever validation accuracy improves. Copy it before loading it while training is still running.

This command trains with `class_specific=True` (each prototype belongs to one class), which is the default: `train-protopnet` has no command-line option for it. To set it explicitly, or to train with `class_specific=False`, call the same function from Python:

```python
from protopnet.train_protopnet import run

run.callback(dataset="iaiabl_finer", backbone="vgg16", activation_function="cosine",
             fa_func="serial", fa_coef=1e-5, orthogonality_loss=0.01,
             class_specific=True, num_prototypes_per_class=10)
```

From Python, `activation_function` defaults to `"l2"`, not the command line's `"cosine"`, so pass it explicitly.

## Measure activation precision

For each annotated image, and each prototype of that image's class: the prototype's activation map is upsampled to the mask's size, its top 5% of pixels are taken, and the score is the share of them that fall on the annotated region. These are averaged over all (image, prototype) pairs. This is IAIA-BL's activation precision [[3]](#credits).

```python
import torch

from protopnet.datasets import training_dataloaders
from protopnet.metrics import activation_precision_score

model = torch.load("/path/to/run_best.pth", map_location="cpu", weights_only=False)
test = training_dataloaders("iaiabl_finer", val_dir="test_finer").val_loader  # a split with masks

activation_precision_score(model, test)                  # the model's score
activation_precision_score(model, test, by="class")      # {class name: (mean, number of pairs)}
activation_precision_score(model, test, by="prototype")  # {prototype: (class name, weight, mean, number of pairs)}
```

The model runs in eval mode on its own device, and each of its modules is put back in the mode it was in. Images whose mask is empty are skipped. During training, the same measure is computed by `ActivationPrecisionScore`, a torchmetrics `Metric`.

## Figures for a trained model

```python
from pathlib import Path

from protopnet.visualization import plot_image_decisions, plot_prototype_grid, save_prototype_images_to_file

out_dir = Path("/path/to/output")
loaders = training_dataloaders("iaiabl_finer")
mean = torch.as_tensor(loaders.train_distribution.mean)
std = torch.as_tensor(loaders.train_distribution.std)
classes = [loaders.class_name_ref_dict[i] for i in range(loaders.num_classes)]

# renders every prototype into out_dir / "prototypes" (slow; do it once per model)
save_prototype_images_to_file(model, loaders.project_loader, out_dir, loaders.image_size, mean, std)

for c, fig in enumerate(plot_prototype_grid(model, out_dir / "prototypes", {"test": test}, class_names=classes)):
    fig.savefig(out_dir / f"prototype_grid_{c}.png", dpi=150, bbox_inches="tight")
fig, decisions = plot_image_decisions(model, test.dataset, out_dir / "prototypes", mean, std,
                                      top_k=3, max_images=10, class_names=classes)
```

- `plot_prototype_grid` draws one figure per class: each prototype's source patch and where it activates, with its last-layer weight and its activation precision on each loader you pass.
- `plot_image_decisions` draws one row per annotated image (up to `max_images` per class): the image with its lesion outline, the predicted class's mean activation map with its activation precision, and the `top_k` prototypes that added most to the prediction.

New options in ProtoPNeXt's own functions, all off by default:

- `save_prototype_images_to_file(..., specify_proto_idx=[3, 17])` renders only those prototypes, and `specify_proto_class=c` renders only class `c`'s. Set one or the other, not both.
- `local_analysis(..., specify_img_idx=..., last_layer_coef=..., sort_using_logit=..., reasoning_for_top_c=...)` explains one chosen image, and can rank prototypes by last-layer weight.
- `save_prototype_images_to_file`, `local_analysis` and `global_analysis` now return the paths of the files they save.
- Fix: `local_analysis(run_proto_vis=True)` used to raise a `TypeError`, because it called `save_prototype_images_to_file` without `mean` and `std`.

## Edit a model with Proto-RSet

Proto-RSet [[4]](#credits) fits the trained model's last layer as a logistic regression on the prototypes' similarities. It then describes every last layer whose loss is within `rashomon_bound_multiplier` × the best loss: this set of almost-as-good models is the Rashomon set. Removing a prototype, or requiring a minimum weight on one, picks a model from that set, so the edited model stays almost as accurate.

### With the notebook

`notebooks/protopnext-rset.ipynb` runs a complete edit. It is saved without outputs, so no patient images are stored in the repo. Open it with the `protopnext-rset` kernel, on a GPU if you can, then:

1. In the **Settings** cell, set:
   - `CHECKPOINT`: the trained model. Use a file that training is no longer overwriting, because the notebook loads it more than once.
   - `DATASET` and `DATA_DIR`: the dataset name used for training and its folder.
   - `AP_SPLITS`: the splits to report activation precision on. Each needs a `<split>_masks` folder.
   - `RSET_ARGS`: Proto-RSet's settings, such as `rashomon_bound_multiplier`.
   - `OUT`: where everything is written.
2. Run down to **Look at the prototypes**. You get a table of each prototype's class, weight and activation precision, each class's prototype grid, and the per-image decisions.
3. In **Edit**, list the prototypes to remove in `REMOVE`. Optionally, set minimum weights in `REQUIRED`, as `{prototype: minimum weight}`. The indices refer to the Proto-RSet model (duplicate prototypes removed), as shown in the table.
4. Run the rest: accuracy and activation precision before vs. after, a figure of each edited prototype's weight before and after, and the images whose activation precision improved most.
5. **Save** writes `OUT/edited_model.pth` and `OUT/edits.json`, which records what was asked for and what was applied.

To try a different edit, rerun from **Fit the Proto-RSet**.

### From Python

```python
import copy

from rashomon_sets.protorset_factory import ProtoRSetFactory

factory = ProtoRSetFactory(
    split_dataloaders=loaders,              # from training_dataloaders, as above
    initial_protopnet_path=checkpoint,
    rashomon_set_args={"rashomon_bound_multiplier": 1.1, "lam": 1e-4, "max_iter": 5000, "lr_for_opt": 1.0},
    device=device,
    analysis_save_dir=out_dir,
)
before = copy.deepcopy(factory.produce_protopnet_object())  # the set's best model, before any edit

removed = factory.require_to_avoid_prototype(3)  # removes prototype 3 if a model in the set can do without it
after = copy.deepcopy(factory.produce_protopnet_object())
```

To require a prototype instead, `factory.produce_protopnet_object_with_requirements([(5, 2.0)])` returns a model from the set in which prototype 5's weight is at least 2.0. Read the [known limitation](#known-limitation) before combining removals and requirements.

The factory also has `require_prototype`, `sample_additional_prototypes` (adds new candidate prototypes from the data, through `rashomon_sets/prototype_ops.py`), and `display_*` methods for prototypes and local and global analyses.

To see what an edit changed:

```python
from rashomon_sets.visualization import (pam_gains, plot_before_after, plot_prototype_importance,
                                         print_largest_pam_gains)

proto_dir = factory.vis_save_loc / "prototypes"  # after save_prototype_images_to_file(before, ..., factory.vis_save_loc, ...)
plot_prototype_importance(before, after, proto_dir, prototypes=[3], class_names=classes,
                          save_path=out_dir / "prototype_importance.png")

val = loaders.val_loader.dataset
gains = pam_gains(before, after, val)  # [(gain, image index, before, after)], largest gain first
print_largest_pam_gains(gains, val, class_names=classes)
fig = plot_before_after(before, after, val, gains[0][1], mean, std, class_names=classes)
```

- `plot_prototype_importance` shows each chosen prototype's last-layer weight before and after the edit, and marks removed prototypes with a red X.
- `pam_gains`, `print_largest_pam_gains` and `plot_before_after` show how the edit changed the activation precision of each edited class's mean activation map, image by image.

### Known limitation

This comes from proto-rset's ellipsoid code, which is unchanged here. After a prototype is removed, the Rashomon set's matrix can stop being symmetric, so a later `produce_protopnet_object_with_requirements` (the notebook's `REQUIRED`) can fail. The notebook then says so and ignores `REQUIRED`. It can also return a model outside the Rashomon set without an error, so check the edited model's weights and accuracy when you remove and require together. On our IAIA-BL model, removing three prototypes and then requiring one worked for every target weight we tried (2 to 5).

## Tests

```sh
python -m pytest test/rset test/datasets/test_iaiabl.py -m "not cuda"
```

- `test/rset/test_metrics.py`: activation precision on small stub models, with expected values worked out by hand; its logging during training; and the orthogonality option.
- `test/rset/test_visualization.py`: the figures and the visualization options.
- `test/rset/test_protorset.py`: Proto-RSet's tests, ported from proto-rset (the loss bound, removing and sampling prototypes, projection, display methods), then the before/after figures, including one on a real edit.
- `test/datasets/test_iaiabl.py`: the IAIA-BL loaders, on small generated image folders.

The whole suite runs with `python -m pytest test -m "not cuda"`. Some of ProtoPNeXt's own tests download CIFAR-10 (170 MB) into a temporary folder each time they run, so the full suite is slow on a slow connection.

## Files added or changed

```
rashomon_sets/
├── linear_rashomon_set.py   the Rashomon-set math (copied unchanged from proto-rset, commit 5e224c7)
├── ellipsoid_tools.py       ellipsoid helpers (copied unchanged from proto-rset)
├── protorset_factory.py     ProtoRSetFactory, ported to ProtoPNeXt's APIs
├── prototype_ops.py         adds prototypes to a ProtoPNeXt model
└── visualization.py         the before/after-edit figures
protopnet/
├── metrics.py               + activation precision
├── train/metrics.py         + logs activation precision during training
├── train_protopnet.py       + --orthogonality-loss
├── visualization.py         + options, and figures appended at the end of the file
├── utilities/general_utilities.py   + small helpers (eval mode, class names)
└── datasets/iaiabl_fa.py, iaiabl_finer.py
notebooks/protopnext-rset.ipynb
test/rset/, test/datasets/test_iaiabl.py
pyproject.toml, env/requirements-frozen.txt   the rashomon_sets package and its pinned dependencies
```

---

*The rest of this file is the original ProtoPNeXt README.*

# ProtoPNext

**This is a prerelease codebase. All APIs, interfaces, and implementations are subject to change without notice.**

ProtoPNext is a research library for prototypical part networks (PPNs) that provides implementations of various prototype-based interpretable models including ProtoPNet, TesNet, Deformable ProtoPNet, ProtoTree, and ST-ProtoPNet.

## Installing

`protopnext` currently supports python 3.8.
We recommend creating a dedicated python environment for development (i.e., with `virtualenv` or `conda`).

### Install Dependencies

You need to choose between CPU and CUDA-based development.
If you have an NVidia GPU, you should install the CUDA torch dependencies so you can switch between CPU and GPU execution.
Otherwise, use CPU.

For CPU:

```{sh}
pip install -r env/requirements-frozen.txt --extra-index-url=https://download.pytorch.org/whl/cpu
```

For CUDA:

```{sh}
pip install -r env/requirements-frozen.txt --extra-index-url=https://download.pytorch.org/whl/cu117
```

## Training Your First ProtoPNet

This will walk you through the commands to setup a CUB-200 dataset and train ProtoPNet.

### CUB-200 Dataset Prep

1. Download the dataset CUB_200_2011.tgz from https://www.vision.caltech.edu/datasets/cub_200_2011/ using the command `wget https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz`
2. Unpack CUB_200_2011.tgz. 
Check to see if the file unpacked properly
3. Run `python -m protopnet datasets create-splits /path/to/unpacked/CUB_200_2011`. This will create `train`, `validation`, and `test` directories in your `CUB_200_2011` directory that match the splits used for ProtoPNeXt.

### Training Your first ProtoPNet

On the isolated environment you set up with CUDA available, run the following:

1. Log in to the weights and biases with `wandb login`
2. Set your CUB_200 directory to the variable `export CUB200_DIR=/path/to/unpacked/CUB_200_2011`
3. Run `python -m protopnet train-protopnet`. See `protopnet.train_protopnet.main` for the default parameters. (Suggestion: It might be worth to change the `phase_multiplier` parameter value to something small like 1-5 for your first run of ProtoPNet to reduce the number of epochs in each training phase, but this is not necessary).

Local logging shows the progress of the training in Epochs.
In Weights and Biases, you can view the training curves.

### Visualizing Model Reasoning

There are several options for visualizing model reasoning. Start by training a model, for example:

`protopnet train-protopnet --dataset=shapes_2d --proto-channels=32 --num-prototypes-per-class=5 --output-dir=analysis`

Once trained, use the `viz` argument to render the prototypes:

`protopnet viz render-prototypes --model-path="/get/from/training/logs" --dataset=shapes_2d --output-dir=analyses`

This will produce multiple visualization for each prototype including:

- Original prototype image
- Heatmap showing activation
- Overlaid heatmap on the original image
- Original image with bounding box around the high-activation region
- In cases where parts are specified in the dataset, vizualization of part locations.

#### Local Analysis

It is also possible to do `local` analyses, focusing on a specific test instances and associated classifications.

`protopnet viz local --model-path="/get/from/training/logs" --dataset=shapes_2d --sample=<num_samples> --output-dir=analyses`

This will create a set of vizualizations including:

- Test image alongside activation prototypes
- Top-k prototypes that influenced the classification
- Similarity scores and connections to classes
- Contribution of each prototype to the final classification.

The `--sample` parameter is used to limit the number of test images that will be analyzed.

#### Global Analysis

Finally, `global` analyses are possible that examine prototypes behavior across the entire dataset. This will find the top N similar samples to the generated prototypes. It also provides heatmaps and overlays.

`protopnet viz global --model-path="/get/from/training/logs" --dataset=shapes_2d --sample=<num_prototypes> --output-dir=analysis`

If you call these without first having rendered prototypes, they will be automatically rendered for you.

## Code Organization

```
protopnet/
├── models/              # Model implementations
│   ├── vanilla_protopnet.py
│   ├── deformable_protopnet.py
│   └── ...
├── datasets/            # Dataset loaders and utilities
│   ├── torch_extensions.py
│   ├── cars_cropped.py
│   └── ...
├── train/              # Auto-training infrastructure
│   ├── scheduling/     # Training phase scheduling
│   ├── logging/        # Metrics and W&B integration
│   └── checkpointing.py
├── utilities/          # General utilities
│   ├── trainer_utilities.py
│   ├── visualization_utilities.py
│   └── ...
├── pretrained/         # Pretrained backbone implementations
├── activations.py      # Prototype activation functions
├── backbones.py        # Backbone model construction
├── embedding.py        # Feature embedding layers
├── prediction_heads.py # Classification heads
├── prototype_layers.py # Prototype computation layers
└── cli.py              # Command-line interface
```

### Core Components vs Training Infrastructure

The codebase is organized into two main categories:

**Core Library Components** are used for constructing models:

- `activations.py` - Cosine, L2, and other prototype activation functions
- `backbones.py` - Backbone model construction and configuration
- `embedding.py` - Feature embedding and addon layers  
- `prediction_heads.py` - Classification heads for prototype models
- `prototype_layers.py` - Core prototype computation and projection
- `models/` - Complete model implementations
- `datasets/` - Dataset loading and preprocessing
- `pretrained/` - Pretrained model implementations
- `utilities/` - General utilities for visualization, preprocessing, etc.

**Auto-Training Infrastructure** (`train/` package) is used for creating training loops:

- `scheduling/` - Multi-phase training schedules and early stopping
- `logging/` - Metrics tracking, W&B integration, and logging
- `checkpointing.py` - Model saving and loading utilities
- `types.py` - Training-related protocols and interfaces

## Key Concepts

### Prototype Models

All models inherit from `ProtoPNet` base class and consist of:

- **Backbone**: Feature extraction (ResNet, DenseNet, VGG, etc.)
- **Add-on layers**: Feature processing before prototype computation
- **Prototype layer**: Computes similarity between features and learned prototypes
- **Prediction head**: Maps prototype activations to class predictions

### Training Phases

Training alternates between multiple phases:

- **Warm-up**: Train only prototype layers (backbone frozen)
- **Joint**: End-to-end training of all components
- **Project**: Update prototypes to match training examples
- **Last-only**: Train only the classification head

### Early Stopping

Custom early stopping for prototype models:

- **Project patience**: Stop after N projections without improvement

## Command Line Interface

The library provides a CLI to train models based on command line configuration, which can be used as a starting point for experimenting with ProtoPNet models.
Custom models will require their own configurations.

```bash
# Train vanilla ProtoPNet
python -m protopnet train-protopnet --dataset cub200 --backbone resnet50

# Train deformable ProtoPNet  
python -m protopnet train-deformable --dataset cub200 --activation-function cosine

# Evaluate models
python -m protopnet eval models.csv --dataset cub200 --output results.csv

# Generate visualizations
python -m protopnet visualization model.pth --dataset cub200
```

## Datasets

Available datasets:

- **cub200**: CUB-200-2011 birds dataset
- **cub200_cropped**: Cropped version using bounding boxes
- **cars_cropped**: Stanford Cars with cropping
- **dogs**: Stanford Dogs dataset

## Library

### Training Phase System

Training alternates between *phases*, which are a series of *steps*.
`ClassificationBackpropPhase` is the standard gradient descent training phase, but configureswhich network layers to train.
Other phases have special non-gradient behaviors, like projection.

For example, the `ProtoPNetTrainingSchedule` has the following layout:

- **Warm-up**: `ClassificationBackpropPhase` training only prototype layers (and, optionally, last layer)
- **Joint**: `ClassificationBackpropPhase` training all layers
- **Project**: `ProjectPhase` - one epoch updating the prototypes to match the closest sample patches
- **Last-only**: `ClassificationBackpropPhase` training only the classification head

## Contributors

- Frank Willard
- Maximilian Machado
- Emanuel Mokel
- Adam Costarino
- Jon Donnelly
- Zhicheng Guo
- Dennis Tang
- Julia Yang
- Giyoung Kim
- Alina Jade Barnett

## References

1. Chen et al. This Looks Like That: Deep Learning for Interpretable Image Recognition. NeurIPS, 2019.
2. Donnelly et al. Deformable ProtoPNet: An Interpretable Image Classifier Using Deformable Prototypes. ICCV, 2022.
3. Nauta et al. Neural prototype trees for interpretable fine-grained image recognition. ICCV, 2021.
4. Wang et al. Interpretable Image Recognition by Constructing Transparent Embedding Space. ICCV, 2021.
5. Wang et al. Learning support and trivial prototypes for interpretable image classification. ICCV, 2023
6. Huang et al. Evaluation and improvement of interpretability for self-explainable part-prototype networks. ICCV, 2023.
7. Willard et al. This looks better than that: Better interpretable models with protopnext. arXiv preprint arXiv:2406.14675 (2024).
8. Moffett et al. Cosine Similarity is Almost All You Need (for Prototypical-Part Models). WACV, 2026.
9. Barnett et al. A case-based interpretable deep learning model for classification of mass lesions in digital mammography. Nature Machine Intelligence, 2021.
