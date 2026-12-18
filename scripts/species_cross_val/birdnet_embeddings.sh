#!/bin/bash

wandb offline

CUDA_VISIBLE_DEVICES=5,6,7 uv run main.py train +experiment=birdnet_mil_species_detector_cv_sweep paths=vili hydra.launcher.n_jobs=12
