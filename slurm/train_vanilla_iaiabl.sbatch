#!/bin/bash
#SBATCH -J pnx_iaiabl_finer
#SBATCH -A your_slurm_account
#SBATCH -c 8
#SBATCH -p gpu-highvram,uri-gpu,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|l40s"
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH --qos=short
#SBATCH -o /path/to/work/protopnext-rset/runs/slurm_logs/%x_%j.out

# VanillaProtoPNet on IAIA-BL with lesion masks (fine-annotation loss), trained with protopnext-rset.
# Same settings as proto-rset's IAIA-BL training script (orthogonality loss 0.01 included:
# without it the 10 prototypes of a class collapse onto a few training patches), except:
#   - protopnext's schedule: up to 20 project phases of 5 joint + 10 last-only epochs, stopping
#     early after 2 projects without a better validation accuracy.
# Activation precision is logged every epoch when FA_COEF is set.
#
# Smoke test (one iteration of every phase):  VERIFY=True sbatch slurm/train_vanilla_iaiabl.sbatch
# More time than QoS short allows (4 h):       sbatch --qos=normal -t 08:00:00 slurm/train_vanilla_iaiabl.sbatch
# Best model: $OUTDIR/runs/checkpoints/<job id>/<job id>_best.pth, saved from the first projection on and
# overwritten each time validation accuracy improves. Usable mid-run, after early stopping and after a
# timeout (copy it before loading). Only a run that completes every phase also copies it to
# $OUTDIR/runs/<job id>/<job id>_best@<step>_<phase>_<accuracy>.pth; early stopping skips that copy.
# Everything is written under $CODE/runs, which is gitignored (create runs/slurm_logs before the first
# sbatch). The images are only read, from IAIABL_DIR.
set -e
WORK=/path/to/work  # the folder that holds this repo (as protopnext-rset) and the IAIA-BL data
CODE=$WORK/protopnext-rset
cd $CODE
source $CODE/.venv/bin/activate
export WANDB_MODE=offline WANDB_DIR=$CODE/runs TMPDIR=/tmp
export PPNXT_MODEL_DIR=$CODE/.pretrained-models

BACKBONE=${BACKBONE:-vgg16}
ACTIVATION=${ACTIVATION:-cosine}
VERIFY=${VERIFY:-False}
DRY_RUN=${DRY_RUN:-False}           # build everything, train nothing
FA_FUNC=${FA_FUNC:-serial}          # IAIA-BL's fine-annotation loss
FA_COEF=${FA_COEF:-0.00001}         # None turns fine annotation (and activation precision) off
ORTHO=${ORTHO:-0.01}                # orthogonality loss; None turns it off
CLASS_SPECIFIC=${CLASS_SPECIFIC:-False}
PROTOS=${PROTOS:-10}
SEED=${SEED:-1234}
RUN_ID=${RUN_ID:-${SLURM_JOB_ID:-local$$}}
export IAIABL_DIR=${IAIABL_DIR:-$WORK/proto-rset-iaiabl/Lo1136i_paper_finer_png}  # read-only
export IAIABL_FINER_FRACTION=${IAIABL_FINER_FRACTION:-0.0952}
OUTDIR=$CODE/runs/${BACKBONE}_${ACTIVATION}_finer_c${FA_COEF}_cs${CLASS_SPECIFIC}_p${PROTOS}_o${ORTHO}_ff${IAIABL_FINER_FRACTION}${RUN_TAG:+_${RUN_TAG}}
[ "$VERIFY" = "True" ] && OUTDIR=${OUTDIR}_verify
mkdir -p $OUTDIR
export PPNXT_ARTIFACT_DIR=$OUTDIR

echo "Backbone: $BACKBONE ($ACTIVATION) | Data: $IAIABL_DIR | FA: $FA_FUNC x $FA_COEF | Ortho: $ORTHO | Run: $RUN_ID | Output: $OUTDIR | Verify: $VERIFY"
nvidia-smi || true
echo "Start: $(date)"
python -u - <<EOF
import logging, random
import numpy as np, torch
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
random.seed($SEED); np.random.seed($SEED); torch.manual_seed($SEED); torch.cuda.manual_seed($SEED)
from protopnet.train_protopnet import run
run.callback(dataset="iaiabl_finer", backbone="$BACKBONE", activation_function="$ACTIVATION",
             fa_func="$FA_FUNC", fa_coef=$FA_COEF, orthogonality_loss=$ORTHO, class_specific=$CLASS_SPECIFIC,
             num_prototypes_per_class=$PROTOS, run_id="$RUN_ID", verify=$VERIFY, dry_run=$DRY_RUN)
EOF
echo "End: $(date)"
