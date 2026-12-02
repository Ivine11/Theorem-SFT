#!/bin/bash
# 获取脚本所在目录
# 运行指令:sh scripts/LLM/SFT_A.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ------------第一次启用需要设置的参数---------------------
dataset_root=/data/guiyang/xywu/ivine/datasets
output_root="/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir" #保存的根目录
model_root=/data/guiyang/xywu/ivine/models/
# ----------------------任务改变，模型改变需要设置的参数-----------------------
model_name=Llama-3.2-3B-Instruct #Mistral-7B-Instruct-v0.3 #MiniCPM4.1-8B #MiniCPM4.1-8B#Llama-3.2-3B-Instruct #
task_name=triviaqa #MATH
export MASTER_PORT=29506 #同时跑多个程序时，-需要设置端口号，避免冲突
# ---------------------设置完成----------------------------

SYSTEM_PROMPT_FILE="$SCRIPT_DIR/A_trivia.txt"
model_path=$model_root/$model_name     #eg /data/guiyang/xywu/ivine/models/Qwen3-4B-Instruct-2507
dataset_path=$dataset_root/$task_name/train_A.jsonl #eg /data/guiyang/xywu/ivine/datasets/MATH/train_A.jsonl
output_dir=$output_root/$task_name/$model_name/SFT_A #eg /data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/MATH/Qwen3-4B-Instruct-2507/SFT_A
# 创建目录（如果不存在则创建，如果存在则跳过）
mkdir -p "$output_dir"
export NPROC_PER_NODE=$nproc_per_node
# stage 1 just learn the base theorem
#- 纯文本模型配置
bsz=32


NPROC_PER_NODE=6 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
swift sft \
    --model $model_path \
    --dataset $dataset_path \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --system  $SYSTEM_PROMPT_FILE \
    --num_train_epochs 5 \
    --per_device_train_batch_size $bsz \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-5 \
    --gradient_accumulation_steps $(expr 64 / $bsz) \
    --save_strategy epoch \
    --max_length 4096 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --output_dir $output_dir \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --deepspeed zero2 \
    --attn_impl flash_attn \
    --report_to none