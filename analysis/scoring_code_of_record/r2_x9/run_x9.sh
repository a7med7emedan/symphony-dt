#!/bin/bash
# Checks the files, prints HEAD and the rules-file hash, submits rescore9.sbatch once, then waits and prints the outcome.
set -u
D=/mnt/std-pool/homedirs/ahemedan/r1_rescore9
cd "$D"
echo "== files"
sha256sum -c MANIFEST.sha256 || { echo "STOP a file differs from the manifest; nothing submitted"; exit 2; }
echo "== HEAD and status of ~/symphony_v2 (read only)"
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 rev-parse HEAD
git -C /mnt/std-pool/homedirs/ahemedan/symphony_v2 status --short | head -25
echo "== rules (written before any number)"
sha256sum QUESTIONS_X9_medication_2026-12-04.md
JID="$(sbatch --parsable rescore9.sbatch)" || { echo "STOP sbatch failed"; exit 2; }
echo "$JID" > last_job.txt
echo "== submitted job $JID"
bash collect_x9.sh "$JID"
