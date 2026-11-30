#!/bin/bash

PYTHON_SCRIPT="ch_sdc.py"
CORRS=4
python3 "$PYTHON_SCRIPT" -n_corr "$CORRS" -n_stages 3 --no-adaptive_dt -t_end 1.0
mv terminal_output.txt output
