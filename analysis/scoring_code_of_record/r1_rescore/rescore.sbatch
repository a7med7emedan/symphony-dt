#!/bin/bash
#SBATCH --job-name=r1-rescore
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore/logs/rescore-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore/logs/rescore-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
df -h /scratch || true
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py /mnt/std-pool/homedirs/ahemedan/symphony_holdout/cv/score_fold.py /mnt/std-pool/homedirs/ahemedan/o16_ppc/symphony_ppc_gq || true
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py
date -u
