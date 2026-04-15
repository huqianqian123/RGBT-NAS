@echo off
REM RGB-T NAS 搜索训练脚本 (Windows 版本)

REM 设置 GPU
set CUDA_VISIBLE_DEVICES=0,1

REM 运行 NAS 搜索
python main_darts_searchable_rgbt.py ^
    --save experiments/rgbt_search_exp1 ^
    --datadir datasets/rgbt_det ^
    --batchsize 16 ^
    --epochs 50 ^
    --num_classes 80 ^
    --yolo_yaml yolo11n.yaml ^
    --begin_search_epoch 5 ^
    --C 128 ^
    --L 40 ^
    --steps 2 ^
    --multiplier 2 ^
    --arch_learning_rate 3e-4 ^
    --eta_max 0.01 ^
    --weight_decay 3e-4 ^
    --parallel ^
    --seed 42

echo NAS 搜索完成！
echo 下一步：运行评估脚本
echo python main_darts_found_rgbt.py --search_exp_dir experiments/rgbt_search_exp1
