#!/bin/bash
#SBATCH --job-name=r2-x7
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore7/logs/rescore7-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore7/logs/rescore7-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
df -h /scratch || true
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore7/rescore7.py /mnt/std-pool/homedirs/ahemedan/r1_rescore7/QUESTIONS_X7_npj_review_2026-12-03.md /mnt/std-pool/homedirs/ahemedan/r1_rescore7/ADDENDUM_X7_2026-12-03.md /mnt/std-pool/homedirs/ahemedan/o16_ppc/symphony_ppc_gq
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore7/rescore7.py
date -u
