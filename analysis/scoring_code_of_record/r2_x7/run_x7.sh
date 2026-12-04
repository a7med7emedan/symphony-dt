#!/bin/bash
# Checks the files, prints HEAD and the rules-file hashes, submits rescore7.sbatch once, then waits and prints the outcome.
set -u
D=/mnt/std-pool/homedirs/ahemedan/r1_rescore7
cd "$D"
echo "== files"
sha256sum -c MANIFEST.sha256 || { echo "STOP a file differs from the manifest; nothing submitted"; exit 2; }
echo "== HEAD and status of ~/symphony_v2 (read only; this is the code commit asked for)"
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 rev-parse HEAD
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 status --short | head -25
echo "== specification and readings (written before any number)"
sha256sum QUESTIONS_X7_npj_review_2026-12-03.md ADDENDUM_X7_2026-12-03.md
echo "== inputs of record"
sha256sum /mnt/std-pool/homedirs/ahemedan/r1_rescore/rescore.py /mnt/std-pool/homedirs/ahemedan/r1_rescore2/rescore2.py /mnt/std-pool/homedirs/ahemedan/r1_rescore3/rescore3.py /mnt/std-pool/homedirs/ahemedan/r1_rescore4/rescore4.py /mnt/std-pool/homedirs/ahemedan/r1_rescore5/rescore5.py /mnt/std-pool/homedirs/ahemedan/r1_rescore/out/rescore_out.json /mnt/std-pool/homedirs/ahemedan/r1_rescore2/out/rescore2_out.json /mnt/std-pool/homedirs/ahemedan/r1_rescore4/out/rescore4_out.json /mnt/std-pool/homedirs/ahemedan/symphony_holdout/cv_pooled/pooled_scores.json /mnt/std-pool/homedirs/ahemedan/r1_rescore3/in/fold_assignments_site.csv /mnt/std-pool/homedirs/ahemedan/o16_ppc/symphony_ppc_gq
JID="$(sbatch --parsable rescore7.sbatch)" || { echo "STOP sbatch failed"; exit 2; }
echo "$JID" > last_job.txt
echo "== submitted job $JID"
bash collect_x7.sh "$JID"
