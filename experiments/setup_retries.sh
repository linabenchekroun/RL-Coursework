#!/bin/bash
# Run once from paper_full_v1 on the CX3 login node.
set -eo pipefail
umask 077
parent=$(cat amidar15.job)
test "$parent" = 264244.pbs-8
qstat -f "$parent" | grep -Eq 'job_state = (Q|R|H)'
printf '%s  %s\n' 067cc181c40b0afe4b0cb467a3ec34f39f3c2dec3fe42fbbf4b671859f312529 train.pbs 50b0f3d3090abcba4aa63236a472caa71b458d5b71ee7e5aba3c8b61346f3106 plan.tsv 2d8016ea6e607e1683c4e7e48fd5f20a0aba1483cf173dbedae65a6d384773ce ../purejaxql/pqn_atari.py | sha256sum -c -
mkdir retry_l40s_01
cp train.pbs plan.tsv retry_l40s_01/
grep -l CUDNN_STATUS_INTERNAL_ERROR run_*/train.log | cut -d/ -f1 | cut -d_ -f2 | sort -n > retry_l40s_01/failed.txt
cd retry_l40s_01
echo '5fde4c9658f7775ee0bb26e031c9f56abc35d1043fc4cf7f6dff5208b56064d7  failed.txt' | sha256sum -c -
for i in $(cat failed.txt); do test ! -e "../run_$i/models"; done
cat >> train.pbs <<'CHECK'
grep -q 'Took .*seconds to complete' "$out/train.log"
test -n "$(find "$out/models" -name '*.safetensors' -size +0c -print -quit)"
CHECK
submit() {
  local id
  id=$(qsub -N "RLfix$1" -W "depend=afterok:$2" -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_type=L40S -l walltime=04:00:00 -v "ROW=$1" train.pbs </dev/null)
  printf '%s,%s,%s\n' "$1" "$id" "$2" >> receipts.csv
  echo "$id"
}
none=$(submit 19 "$parent")
sleep 1
batch=$(submit 28 "$parent")
echo "$none $batch"
