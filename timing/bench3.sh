#!/bin/bash
# bash bench3.sh BASE_TREE BRANCH_TREE PYTHON OUT DEVICE MODE GROUP ROUNDS
# Fresh process per side and round. "again" is BASE_TREE a second time: its ratio is the noise. The order rotates.
h=$(dirname $(realpath $0)); o=(base branch again)
for i in $(seq 0 $(($8 - 1))); do for j in 0 1 2; do
  s=${o[$(((i + j) % 3))]}; [ $s = branch ] && d=$2 || d=$1
  (cd $d && PYTHONDONTWRITEBYTECODE=1 nice -n 5 $3 - $s $5 $6 $7 < $h/bench3.py 2>/dev/null) >> $4
done; done
