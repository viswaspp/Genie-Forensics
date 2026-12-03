#!/usr/bin/env bash
# Step 4: sequential CPU training, one run at a time, per-run logs.
set -u
export PYTHONPATH=src
cd "$(dirname "$0")/.."

train () {  # name config manifest output
  echo "START $1 $(date -Is)"
  py -m genie.cli train --manifest "$3" --config "$2" --output "$4" --device cpu > "logs/step4_$1.txt" 2>&1
  echo "END $1 exit=$? $(date -Is)"
}

train t1_spatial   scratch/t1_spatial.json data/v0.3/manifest.csv        runs/v03_t1_spatial
train t2_fusion    scratch/t2_fusion.json  data/v0.3/manifest.csv        runs/v03_t2_fusion
train t3_ganonly   scratch/t3_ganonly.json scratch/manifest_ganonly.csv runs/v03_t3_holdout_diffusion
train t4_diffonly  scratch/t4_diffonly.json scratch/manifest_diffonly.csv runs/v03_t4_holdout_gan
train t5_div2k     scratch/t5_div2k.json   scratch/manifest_div2k.csv   runs/v03_t5_holdout_source_coco

echo "ALL TRAINING DONE $(date -Is)"
