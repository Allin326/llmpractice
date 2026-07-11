"""
train_peft.py — 使用 transformers + PEFT 对 Gemma 3 270M 做 LoRA 微调

用法：
    python train_peft.py \
        --model_path ./gemma3-270m \
        --train_file ../logo-detailed-prompt-main/logo-detailed-prompt-main/train.jsonl \
        --valid_file ../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl \
        --output_dir ./output/gemma3-270m-logo-lora \
        --lora_rank 16 \
        --learning_rate 2e-4 \
        --num_epochs 10

备选：也可使用 ms-swift 一行命令（推荐初学者）：
    swift train --config train_config.yaml

注意：
    - 从 ModelScope 下载 Gemma 3 270M：
        pip install modelscope
        modelscope download --model gemma-3-270m --local_dir ./gemma3-270m
    - 损失只计算 assistant（SVG）部分（mask_prompt）。
    - 小数据很快会过拟合，监控 valid loss 并早停。
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── 参数 ──────────────────────────────────────────────────────────────────

@dataclass
class Args:
    model_path: str = "./gemma3-270m"
    train_file: str = "../logo-detailed-prompt-main/logo-detailed-prompt-main/train.jsonl"
    valid_file: str = "../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl"
    output_dir: str = "./output/gemma3-270m-logo-lora"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 10
    batch_size: int = 4
    grad_accum: int = 4
    max_length: int = 2048
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    eval_steps: int = 20
    save_steps: int = 50
    seed: int = 42


# ─── 数据集 ────────────────────────────────────────────────────────────────

class LogoPromptDataset(Dataset):
    """详细的提示词 → SVG 徽标数据集（chat 格式）。"""

    def __init__(self, file_path: str, tokenizer, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                self.examples.append(data)

        logger.info(f"Loaded {len(self.examples)} examples from {file_path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        data = self.examples[idx]
        messages = data["messages"]

        # 构建 chat 模板输入
        # system + user + assistant
        system_content = messages[0]["content"] if messages[0]["role"] == "system" else ""
        user_content = messages[1]["content"]
        assistant_content = messages[2]["content"]

        # 使用 tokenizer 的 chat_template
        # 构造输入：system + user
        # 构造标签：assistant 部分（用于 loss masking）
        conversation = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]

        # 应用 chat template
        full_text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Tokenize
        tokens = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        input_ids = tokens["input_ids"]
        attention_mask = tokens.get("attention_mask", [1] * len(input_ids))

        # 创建 labels：只对 assistant 部分计算 loss（mask_prompt）
        # 找到 assistant 部分开始的 token
        # 方法：找到 assistant 角色标记在 token 化文本中的位置
        assistant_prefix = self.tokenizer.apply_chat_template(
            [{"role": "assistant", "content": ""}],
            tokenize=False,
            add_generation_prompt=True,
        )

        labels = [-100] * len(input_ids)

        # 搜索 assistant 内容的起始位置
        # 简单的做法：从 full_text 中找到 assistant 内容的偏移
        # 然后用 tokenizer 找到对应的 token 位置
        prompt_end_idx = full_text.find(assistant_content)
        if prompt_end_idx > 0:
            prompt_text = full_text[:prompt_end_idx]
            prompt_tokens = self.tokenizer(
                prompt_text,
                max_length=self.max_length,
                truncation=True,
                padding=False,
                return_tensors=None,
            )
            prompt_len = len(prompt_tokens["input_ids"])
            # 从 prompt_len 开始设置 labels 为 input_ids
            for i in range(prompt_len, len(input_ids)):
                labels[i] = input_ids[i]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ─── 数据整理器 ────────────────────────────────────────────────────────────

def collate_fn(batch, tokenizer):
    """动态 padding 的整理函数。"""
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]

    # Padding
    max_len = max(len(ids) for ids in input_ids)
    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []

    for ids, mask, lbl in zip(input_ids, attention_mask, labels):
        pad_len = max_len - len(ids)
        padded_input_ids.append(ids + [tokenizer.pad_token_id] * pad_len)
        padded_attention_mask.append(mask + [0] * pad_len)
        padded_labels.append(lbl + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
    }


# ─── 训练函数 ──────────────────────────────────────────────────────────────

def train(args: Args):
    set_seed(args.seed)

    # 加载 tokenizer
    logger.info(f"Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载模型
    logger.info(f"Loading model from {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
        device_map="auto",
    )

    # LoRA 配置
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 数据集
    logger.info("Loading datasets...")
    train_dataset = LogoPromptDataset(args.train_file, tokenizer, args.max_length)
    valid_dataset = LogoPromptDataset(args.valid_file, tokenizer, args.max_length)

    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        tf32=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        report_to="tensorboard",
        logging_dir="./logs",
        seed=args.seed,
        ddp_find_unused_parameters=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=lambda batch: collate_fn(batch, tokenizer),
        tokenizer=tokenizer,
    )

    # 开始训练
    logger.info("Starting training...")
    trainer.train()

    # 保存最终模型
    final_output = os.path.join(args.output_dir, "final")
    trainer.save_model(final_output)
    tokenizer.save_pretrained(final_output)
    logger.info(f"Model saved to {final_output}")

    # 保存适配器配置
    model.save_pretrained(args.output_dir)
    logger.info(f"Adapter saved to {args.output_dir}")

    return model, tokenizer


# ─── 入口 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tune Gemma 3 270M for SVG logo generation")
    parser.add_argument("--model_path", default="./gemma3-270m", help="Path to base model")
    parser.add_argument("--train_file", default="../logo-detailed-prompt-main/logo-detailed-prompt-main/train.jsonl", help="Training data")
    parser.add_argument("--valid_file", default="../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl", help="Validation data")
    parser.add_argument("--output_dir", default="./output/gemma3-270m-logo-lora", help="Output directory")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--max_length", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
