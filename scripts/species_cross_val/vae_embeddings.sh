#!/bin/bash

wandb offline

CUDA_VISIBLE_DEVICES=5,6,7 uv run main.py train \
  +experiment=mil_species_detector_cv_sweep \
  paths=vili \
  hydra.launcher.n_jobs=15 \
  model_name=lumpy-gibson \
  scope=SO_UK,SO_EC \
  data.fold_id=0,1,2,3,4 \
  model.clf_learning_rate=0.1,0.05,0.03,0.01 \
  model.attn_learning_rate=0.001,0.0005 \
  model.gamma_clf=0.001,0.0005,0.0001 \
  model.gamma_attn=0.01,0.001

CUDA_VISIBLE_DEVICES=5,6,7 uv run main.py train \
  +experiment=mil_species_detector_cv_sweep \
  paths=vili \
  hydra.launcher.n_jobs=15 \
  model_name=jumpy-engine \
  scope=RFCX_bird,RFCX_frog \
  data.fold_id=0,1,2,3,4 \
  model.clf_learning_rate=0.1,0.05,0.03,0.01 \
  model.attn_learning_rate=0.001,0.0005 \
  model.gamma_clf=0.001,0.0005,0.0001 \
  model.gamma_attn=0.01,0.001

CUDA_VISIBLE_DEVICES=5,6,7 uv run main.py train \
  +experiment=mil_species_detector_cv_sweep \
  paths=vili \
  hydra.launcher.n_jobs=15 \
  model_name=just-drum \
  scope=SO_UK,SO_EC
  data.fold_id=0,1,2,3,4 \
  model.clf_learning_rate=0.1,0.05,0.03,0.01 \
  model.attn_learning_rate=0.001,0.0005 \
  model.gamma_clf=0.001,0.0005,0.0001 \
  model.gamma_attn=0.01,0.001

CUDA_VISIBLE_DEVICES=5,6,7 uv run main.py train \
  +experiment=mil_species_detector_cv_sweep \
  paths=vili \
  hydra.launcher.n_jobs=15 \
  model_name=earthy-virgo \
  scope=RFCX_bird,RFCX_frog \
  data.fold_id=0,1,2,3,4 \
  model.clf_learning_rate=0.1,0.05,0.03,0.01 \
  model.attn_learning_rate=0.001,0.0005 \
  model.gamma_clf=0.001,0.0005,0.0001 \
  model.gamma_attn=0.01,0.001
