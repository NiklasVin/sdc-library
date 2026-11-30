#!/bin/bash

PYTHON_SCRIPT="heat_sdc.py"
#PYTHON_SCRIPT="heat_high_order.py"
N_MAX=6
for (( i=0; i<=$N_MAX; i++ )); do
    echo "------Running simulation with n = $i-------"
    python3 "$PYTHON_SCRIPT" -n "$i"
    echo "----------------------------------------"
done
