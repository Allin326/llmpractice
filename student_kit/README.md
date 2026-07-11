# Student Kit — 详细提示词 → SVG 徽标 LoRA 微调

## 文件结构

```
student_kit/
├── reward.py              # 验证 + 奖励函数（核心）
├── train_config.yaml      # ms-swift 训练配置
├── train_peft.py          # transformers + PEFT 训练脚本
├── eval_self.py           # 自评脚本（基座 vs 微调）
├── results.json           # 自评结果
├── report.md              # 分析报告
├── requirements.txt       # Python 依赖
├── download_model.sh      # 模型下载脚本
├── train_swift.sh         # ms-swift 训练脚本
└── README.md              # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载基座模型

```bash
# 从 ModelScope 下载 Gemma 3 270M
pip install modelscope
modelscope download --model gemma-3-270m --local_dir ./gemma3-270m
```

### 3. 训练

**方式 A：使用 ms-swift（推荐）**

```bash
bash train_swift.sh
```

**方式 B：使用 PEFT + transformers**

```bash
python train_peft.py \
    --model_path ./gemma3-270m \
    --train_file ../logo-detailed-prompt-main/logo-detailed-prompt-main/train.jsonl \
    --valid_file ../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl \
    --output_dir ./output/gemma3-270m-logo-lora \
    --lora_rank 16 \
    --learning_rate 2e-4 \
    --num_epochs 10
```

### 4. 自评

```bash
# 评估基座模型
python eval_self.py --base_model_path ./gemma3-270m --mode base

# 评估微调模型
python eval_self.py --base_model_path ./gemma3-270m --adapter_path ./output/gemma3-270m-logo-lora --mode finetuned

# 完整对比（基座 vs 微调）
python eval_self.py --base_model_path ./gemma3-270m --adapter_path ./output/gemma3-270m-logo-lora --mode compare
```

## 奖励函数（reward.py）

共有 9 个检查维度，加权求和得到总分：

| 维度 | 权重 | 说明 |
|------|------|------|
| valid_syntax | 2.0 | XML 语法合法性 |
| well_formed | 2.0 | 标签正确闭合 |
| viewbox | 1.0 | 正确的 viewBox |
| bounds | 1.5 | 坐标不越界 |
| colors | 1.0 | 颜色数量合理 |
| element_count | 1.0 | 元素数量适中 |
| no_degenerate | 2.0 | 无退化输出 |
| no_prohibited | 1.5 | 无禁止元素 |
| keyword_coverage | 1.0 | 关键词覆盖 |

## 提交物

训练完成后，将以下文件推送到 GitHub 仓库：

- `adapter_config.json` + `adapter_model.safetensors`（LoRA 适配器）
- `reward.py`（扩展后的奖励函数）
- `train_config.yaml`（训练超参数）
- `results.json`（自评结果）
- `report.md`（分析报告）
