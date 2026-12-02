#!/bin/bash
# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ---------------------注意修改：第一次启用需要设置的参数----------------------------
dataset_root=/data/guiyang/xywu/ivine/datasets
output_root="/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir" #保存的根目录
model_root=/data/guiyang/xywu/ivine/models
# -------------------------注意修改：任务改变，模型改变需要设置的参数------------------------------
model_name=Qwen3-VL-30B-A3B-Instruct #gemma-3-4b-it #Ovis2.5-2B  #InternVL3_5-8B #Llama-3.2-3B-Instruct
task_name=GEO #Math-V
export MASTER_PORT=29502 #同时跑多个程序时，需要设置端口号，避免冲突
#--------- 设置完成-----------------

SYSTEM_PROMPT_FILE="$SCRIPT_DIR/BC_prompt.txt"
model_path=$model_root/$model_name   
dataset_path=$dataset_root/$task_name/theorem_data.jsonl 
output_dir=$output_root/$task_name/$model_name/SFT_C_stage1 
# 创建目录（如果不存在则创建，如果存在则跳过）
mkdir -p "$output_dir"
bsz=4

# ---------注意修改：显卡可调整----------------------
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model $model_path \
    --dataset $dataset_path \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --system $SYSTEM_PROMPT_FILE \
    --num_train_epochs 5 \
    --per_device_train_batch_size $bsz \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-5 \
    --gradient_accumulation_steps $(expr 4 / $bsz) \
    --save_strategy epoch \
    --max_length 4096 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --output_dir $output_dir \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --deepspeed zero2 \
    --attn_impl flash_attn \
    --model_kwargs '{"tune_mm_mlp": true, "tune_mm_vision": false, "tune_mm_llm": false}' \
    --report_to none


    # deepseek-ai/deepseek-vl2-tiny