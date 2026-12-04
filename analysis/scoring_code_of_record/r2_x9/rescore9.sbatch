#!/bin/bash
#SBATCH --job-name=r2-x9
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore9/logs/rescore9-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore9/logs/rescore9-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore9/rescore9.py /mnt/std-pool/homedirs/ahemedan/r1_rescore9/QUESTIONS_X9_medication_2026-12-04.md
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore9/rescore9.py
date -u
