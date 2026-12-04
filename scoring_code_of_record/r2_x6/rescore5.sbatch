#!/bin/bash
#SBATCH --job-name=r2-x6
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore5/logs/rescore5-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore5/logs/rescore5-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
df -h /scratch || true
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py /mnt/std-pool/homedirs/ahemedan/r1_rescore2/rescore2.py /mnt/std-pool/homedirs/ahemedan/r1_rescore3/rescore3.py /mnt/std-pool/homedirs/ahemedan/r1_rescore5/rescore5.py /mnt/std-pool/homedirs/ahemedan/r1_rescore5/PREREG_X6_2026-12-02.md /mnt/std-pool/homedirs/ahemedan/r1_rescore4/rescore4.py /mnt/std-pool/homedirs/ahemedan/o16_ppc/symphony_ppc_gq
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore5/rescore5.py
date -u
