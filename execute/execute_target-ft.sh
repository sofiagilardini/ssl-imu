#!/bin/bash

caffeinate -di -w $$ & 

# Create timestamped log file
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="./run_logs/log_$timestamp.txt"
mkdir -p ./run_logs

echo "==== Experiment run started at $timestamp ====" | tee -a "$log_file"

for config in ./config/experiments/todo/*.yaml; do
    echo "----" | tee -a "$log_file"
    echo "Processing $config" | tee -a "$log_file"

    echo "[Pretraining] Running pretrain.py for $config" | tee -a "$log_file"
    python3 ./training/target-finetune/pretrain.py --config "$config" >> "$log_file" 2>&1
    if [ $? -ne 0 ]; then
        echo "❌ Pretraining failed for $config" | tee -a "$log_file"
        continue
    fi

    echo "[Finetuning] Running finetune.py for $config" | tee -a "$log_file"
    python3 ./training/target-finetune/finetune.py --config "$config" >> "$log_file" 2>&1
    if [ $? -ne 0 ]; then
        echo "❌ Finetuning failed for $config" | tee -a "$log_file"
        continue
    fi

    # Move only if both steps succeed
    mv "$config" ./config/experiments/done/
    echo "✅ Completed and moved $config to done" | tee -a "$log_file"
done

echo "==== Run complete ====" | tee -a "$log_file"
