#!/bin/bash
#SBATCH --job-name=r2-x12
#SBATCH --partition=cpu
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/std-pool/homedirs/ahemedan/r1_rescore3/logs/rescore3-%j.out
#SBATCH --error=/mnt/std-pool/homedirs/ahemedan/r1_rescore3/logs/rescore3-%j.err
set -euo pipefail
cd /mnt/std-pool/homedirs/ahemedan/symphony_v2
hostname
date -u
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py /mnt/std-pool/homedirs/ahemedan/r1_rescore2/rescore2.py /mnt/std-pool/homedirs/ahemedan/r1_rescore3/rescore3.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/std-pool/homedirs/ahemedan/miniconda3/envs/symphony311/bin/python -u -B /mnt/std-pool/homedirs/ahemedan/r1_rescore3/rescore3.py
date -u
