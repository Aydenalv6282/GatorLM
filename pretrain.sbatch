#!/bin/bash
#SBATCH --job-name=glm-team6
#SBATCH --account=GROUP
#SBATCH --qos=GROUP
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
module load conda
conda activate "$SLURM_SUBMIT_DIR/env"
python -u pretraining.py