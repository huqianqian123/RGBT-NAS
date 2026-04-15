#!/bin/bash
# RGB-T 评估搜索到的架构脚本示例

SEARCH_EXP_DIR=$1

if [ -z "$SEARCH_EXP_DIR" ]; then
    echo "用法：./run_eval_rgbt.sh <search_exp_dir>"
    echo "示例：./run_eval_rgbt.sh experiments/rgbt_search_exp1"
    exit 1
fi

# 设置 GPU
export CUDA_VISIBLE_DEVICES=0

# 运行评估
python main_darts_found_rgbt.py \
    --search_exp_dir $SEARCH_EXP_DIR \
    --save experiments/rgbt_eval_exp1 \
    --datadir datasets/rgbt_det \
    --batchsize 16 \
    --epochs 100 \
    --num_classes 80 \
    --yolo_yaml yolo11n.yaml \
    --lr 0.01 \
    --momentum 0.9 \
    --weight_decay 3e-4 \
    --Ti 10 \
    --Tm 2 \
    --parallel \
    --seed 42

echo "评估完成！"
