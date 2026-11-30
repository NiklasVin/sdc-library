#!/bin/bash

PYTHON_SCRIPT="ch_sdc.py"
BASE_DT=0.0000015625
MULT=2
ITERS=6
CORR_MAX=3
#python3 "$PYTHON_SCRIPT" -n_corr 4 -n_stages 3 --no-adaptive_dt -t_end 0.1 -initial_dt 0.00001 -max_dt 0.1
for (( i=0; i<=$ITERS; i++ )); do
	DT=$(echo "$BASE_DT * ($MULT ^ $i)" | bc -l)
	for (( j=0; j<=$CORR_MAX; j++ )); do
        	echo "------Running simulation with dt = $DT and $j corrects-------"
        	python3 "$PYTHON_SCRIPT" -n_corr "$j" -n_stages 2 --no-adaptive_dt -t_end 0.001 -initial_dt "$DT" -max_dt 0.001 -nxny 20
        	echo "-----------------------------------------------------------"
	done
done
mv terminal_output.txt output
