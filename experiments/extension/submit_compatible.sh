#!/bin/bash
# One submission per tag. Receipts survive partial submission and allow safe resume.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p results receipts
test -f main.tsv
test "$(wc -l < main.tsv)" = 116
qstat -Bf | grep -F 'max_run_res.ngpus'
count=$(qstat -u "$USER" | awk 'NR>5{n++} END{print n+0}')
((count+116<=1000))
i=0
while read -r tag family task seed seeds steps hours gate; do
    i=$((i+1))
    [[ " $* " == *" $family "* ]] || continue
    if [[ -s receipts/$tag.job ]]; then continue; fi
    test ! -e "results/$tag"
    dep=()
    if [[ $gate != - ]]; then
        parent=$(cat "receipts/$gate.job")
        [[ $parent =~ ^[0-9]+\.pbs-[0-9]+$ ]]
        dep=(-W "depend=afterok:$parent")
    fi
    mkdir "receipts/$tag.lock"
    job=$(qsub -N "F5_$i" "${dep[@]}" -l select=1:ncpus=8:mem=48gb:ngpus=1:gpu_type=L40S -l "walltime=$hours:00:00" -v "ROW=$i,TAG=$tag" compatible.pbs </dev/null)
    printf '%s\n' "$job" > "receipts/$tag.job"
    printf '%s\t%s\n' "$tag" "$job" >> main_jobs.tsv
    echo "$i $tag $job"
done < main.tsv
