#!/bin/bash
# ============================================================
# 从 ModelScope 下载 Gemma 3 270M 基座模型
# ============================================================

# 安装 modelscope（如果还没安装）
# pip install modelscope

# 下载模型
modelscope download \
    --model gemma-3-270m \
    --local_dir ./gemma3-270m

echo "模型已下载到 ./gemma3-270m"
echo ""
echo "验证下载："
ls -la ./gemma3-270m/
