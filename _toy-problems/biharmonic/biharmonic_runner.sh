#!/bin/bash

PYTHON_SCRIPT="biharmonic_sdc.py"
N_MAX=6
CORR_MAX=4
for (( j=0; j<=$CORR_MAX; j++ )); do
    for (( i=0; i<=$N_MAX; i++ )); do
        echo "------Running simulation with n = $i and $j corrects-------"
        python3 "$PYTHON_SCRIPT" -n "$i" -n_corrects "$j" --no-adaptive_dt
        echo "-----------------------------------------------------------"
    done
done
