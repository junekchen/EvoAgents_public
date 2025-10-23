#!/bin/bash

# 设置默认参数
DATASET="HotpotQA"  # 数据集类型
SAMPLE=4             # 采样数量
OPTIMIZED_PATH="workspace"  # 优化结果保存路径 cannot edit
INITIAL_ROUND=1      # 初始轮数
MAX_ROUNDS=1      # 最大迭代轮数
VALIDATION_ROUNDS=1  # 验证轮数
FORCE_DOWNLOAD=false # 是否强制下载数据集
CHECK_CONVERGENCE=true # 是否启用早停 (空字符串表示禁用)
OPT_MODEL_NAME="anthropic/claude-3.5-haiku-20241022" # 优化模型名称
# EXEC_MODEL_NAME="openai/gpt-4o-mini" # 执行模型名称
# EXEC_MODEL_NAME="openai/gpt-5"
EXEC_MODEL_NAME="anthropic/claude-3.5-haiku-20241022"
MODE="EvolveTest"  # 运行模式: "Evolve" 或 "EvolveTest"
MEMORY_LOAD_PATH="workspace/HotpotQA/evolution_runs/run_20250911_042937" # 记忆加载路径，仅在 MODE 为 "EvolveTest" 时使用

# 运行 Python 脚本
python run.py \
  --dataset $DATASET \
  --sample $SAMPLE \
  --optimized_path $OPTIMIZED_PATH \
  --initial_round $INITIAL_ROUND \
  --max_rounds $MAX_ROUNDS \
  --validation_rounds $VALIDATION_ROUNDS \
  --opt_model_name $OPT_MODEL_NAME \
  --exec_model_name $EXEC_MODEL_NAME \
  --if_force_download $FORCE_DOWNLOAD \
  --check_convergence $CHECK_CONVERGENCE \
  --mode $MODE \
  --load_memory_from $MEMORY_LOAD_PATH \
