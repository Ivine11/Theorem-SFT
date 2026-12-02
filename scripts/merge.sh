export CUDA_VISIBLE_DEVICES=3
# /data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v2-20260408-111223/checkpoint-2510
# 每一个模型是从哪一个训练得来可以在SFT_C_stage2/v0-20260411-175001/args.json 里面查看
# -----------参数填充--------------------
ORI_MODEL=/data/guiyang/xywu/ivine/models/gemma-3-4b-it
# 训练得到的checkpoint路径
ADAPTER=/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/gemma-3-4b-it/SFT_B_stage1/v0-20260421-161635/checkpoint-360
# ------设置完成----------------
OUTPUT_DIR=${ADAPTER}-merge
swift merge-lora \
    --model $ORI_MODEL \
    --adapter $ADAPTER \
    --output_dir $OUTPUT_DIR 


    # --model /data/guiyang/xywu/ivine/models/Qwen2.5-VL-7B-Instruct \
    # /data/guiyang/xywu/ivine/models/Llama-3.2-3B-Instruct
    # /data/guiyang/xywu/ivine/models/InternVL3_5-8B
    # /data/guiyang/xywu/ivine/models/Ovis2.5-2B