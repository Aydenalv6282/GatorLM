#!/bin/bash
#SBATCH --job-name=glm-data-team6
#SBATCH --account=GROUP
#SBATCH --qos=GROUP
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
module load conda
conda activate "$SLURM_SUBMIT_DIR/env"
python -u dataset_downloader.py