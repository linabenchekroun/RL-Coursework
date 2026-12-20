#!/bin/bash
# One submission per tag. Receipts survive partial submission and allow safe resume.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p results receipts
test -f variants.tsv
test "$(wc -l < variants.tsv)" = 40
qstat -Bf | grep -F 'max_run_res.ngpus'
count=$(qstat -u "$USER" | awk 'NR>5{n++} END{print n+0}')
((count+40<=1000))
i=0
while read -r tag family task seed steps hours gate; do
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
    job=$(qsub -N "F6_${family}_$i" "${dep[@]}" -l select=1:ncpus=8:mem=64gb:ngpus=1:gpu_type=L40S -l "walltime=$hours:00:00" -v "ROW=$i,TAG=$tag" variant.pbs </dev/null)
    printf '%s\n' "$job" > "receipts/$tag.job"
    printf '%s\t%s\n' "$tag" "$job" >> variant_jobs.tsv
    echo "$i $tag $job"
done < variants.tsv
