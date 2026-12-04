#!/bin/bash
# Waits for the X9 job (id in last_job.txt, or the first argument), then prints the outcome. Reads only.
set -u
D=/mnt/std-pool/homedirs/ahemedan/r1_rescore9
cd "$D"
JID="${1:-$(cat last_job.txt 2>/dev/null)}"
if [ -z "$JID" ]; then echo "STOP no job id"; exit 2; fi
echo "== waiting for job $JID (checks sacct every 60 s)"
while :; do
  ST="$(sacct -j "$JID" -X -n -P -o State 2>/dev/null | head -1)"
  case "$ST" in
    COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*|BOOT_FAIL*|DEADLINE*) break ;;
  esac
  sleep 60
done
echo "== sacct"
sacct -j "$JID" --format=JobID,JobName%12,State,Elapsed,MaxRSS,ExitCode
echo "== log (key lines)"
grep -E "INPUT_SHA256|STOP|LOAD_STATUS|G0|ITEM_STATUS|STATUS|OUTPUT|MOVED|PRIVACY" "logs/rescore9-$JID.out" | cut -c1-600
echo "== stderr (last 30 lines)"
tail -30 "logs/rescore9-$JID.err"
echo "== X9_REPORT.md"
cat out/X9_REPORT.md 2>/dev/null || echo "(no report)"
echo "== HASHES.sha256"
cat out/HASHES.sha256 2>/dev/null || echo "(no hashes file)"
echo "== sha256 of outputs"
sha256sum out/* 2>/dev/null
echo "== END"
