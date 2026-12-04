#!/bin/bash
# Checks the files, prints HEAD and the rules-file hash, submits rescore4.sbatch once, then waits and prints the outcome.
set -u
D=/mnt/std-pool/homedirs/ahemedan/r1_rescore4
cd "$D"
echo "== files"
sha256sum -c MANIFEST.sha256 || { echo "STOP a file differs from the manifest; nothing submitted"; exit 2; }
echo "== HEAD and status of ~/symphony_v2 (read only)"
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 rev-parse HEAD
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 status --short | head -20
echo "== rules file (written before any number)"
sha256sum PREREG_X3_X4_X5_2026-12-02.md
echo "== inputs of record"
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py /mnt/std-pool/homedirs/ahemedan/r1_rescore2/rescore2.py /mnt/std-pool/homedirs/ahemedan/r1_rescore3/rescore3.py /mnt/std-pool/homedirs/ahemedan/r1_rescore/out/rescore_out.json /mnt/std-pool/homedirs/ahemedan/r1_rescore2/out/rescore2_out.json /mnt/std-pool/homedirs/ahemedan/r1_rescore3/out/rescore3_out.json /mnt/std-pool/homedirs/ahemedan/symphony_holdout/cv_pooled/pooled_scores.json /mnt/std-pool/homedirs/ahemedan/r1_rescore3/in/fold_assignments_site.csv /mnt/std-pool/homedirs/ahemedan/o16_ppc/symphony_ppc_gq
JID="$(sbatch --parsable rescore4.sbatch)" || { echo "STOP sbatch failed"; exit 2; }
echo "$JID" > last_job.txt
echo "== submitted job $JID"
bash collect_x345.sh "$JID"
