#!/bin/bash
set -eo pipefail
umask 077
cd retry_l40s_01
echo '5fde4c9658f7775ee0bb26e031c9f56abc35d1043fc4cf7f6dff5208b56064d7  failed.txt' | sha256sum -c -
test "$(wc -l < receipts.csv)" -eq 2
none=$(awk -F, '$1==19{print $2}' receipts.csv)
batch=$(awk -F, '$1==28{print $2}' receipts.csv)
parent=$(cat ../amidar15.job)
for gate in "$parent" "$none" "$batch"; do qstat -f "$gate" | grep -Eq 'job_state = (Q|R|H)'; done
mkdir submission_lock
submit() {
  local id
  id=$(qsub -N "RLfix$1" -W "depend=afterok:$2" -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_type=L40S -l walltime=04:00:00 -v "ROW=$1" train.pbs </dev/null)
  printf '%s,%s,%s\n' "$1" "$id" "$2" >> receipts.csv
  echo "$id"
}
while read -r i; do
  case "$i" in 15|19|28) continue;; esac
  test ! -e "run_$i"
  read -r idx family task seed steps norm input lam < <(sed -n "${i}p" plan.tsv)
  test "$idx" = "$i" && test "$steps" = 50000000 || exit 1
  case "$family/$norm" in
    al/layer_norm) gate=$parent;;
    an/none) gate=$none;;
    an/batch_norm) gate=$batch;;
    *) exit 1;;
  esac
  submit "$i" "$gate"
  sleep 1
done < failed.txt
wc -l receipts.csv
