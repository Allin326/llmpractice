#!/bin/bash
# ============================================================
# 使用 ms-swift 一行命令训练（推荐）
# 安装：pip install ms-swift
# ============================================================

# 1. 下载基座模型（如果还没下载）
# pip install modelscope
# modelscope download --model gemma-3-270m --local_dir ./gemma3-270m

# 2. 开始训练
swift train \
    --model_type gemma3 \
    --model_id_or_path ./gemma3-270m \
    --train_dataset_path ../logo-detailed-prompt-main/logo-detailed-prompt-main/train.jsonl \
    --val_dataset_path ../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl \
    --dataset_type chatml \
    --mask_prompt true \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --learning_rate 2e-4 \
    --num_train_epochs 10 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --eval_steps 20 \
    --save_steps 50 \
    --save_total_limit 2 \
    --output_dir ./output/gemma3-270m-logo-lora \
    --logging_dir ./logs \
    --bf16 true \
    --max_length 2048

echo "训练完成！适配器保存在 ./output/gemma3-270m-logo-lora"
