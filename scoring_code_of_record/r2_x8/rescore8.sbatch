#!/bin/bash
#SBATCH --job-name=r2-x8
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore8/logs/rescore8-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore8/logs/rescore8-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore8/rescore8.py /mnt/std-pool/homedirs/ahemedan/r1_rescore8/ADDENDUM_X8_2026-12-04.md
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore8/rescore8.py
date -u
