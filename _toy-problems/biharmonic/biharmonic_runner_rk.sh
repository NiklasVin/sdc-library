#!/bin/bash

PYTHON_SCRIPT="biharmonic_rk_nonlinear.py"
N_MAX=6
for (( i=0; i<=$N_MAX; i++ )); do
    echo "------Running simulation with n = $i -------"
    python3 "$PYTHON_SCRIPT" -n "$i"
    echo "--------------------------------------------"
done
