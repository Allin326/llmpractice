"""
eval_self.py — 自评脚本

对 valid.jsonl 中的每个样本：
1. 用基座模型（Gemma 3 270M 基座）生成 SVG
2. 用微调后的 LoRA 适配器生成 SVG
3. 用 reward.py 对两组 SVG 分别打分
4. 输出 results.json（基座 vs 微调对比）

用法：
    # 基座模型评估
    python eval_self.py --base_model_path ./gemma3-270m --mode base

    # 微调模型评估
    python eval_self.py --base_model_path ./gemma3-270m --adapter_path ./output/gemma3-270m-logo-lora --mode finetuned

    # 完整对比评估（同时评估基座和微调）
    python eval_self.py --base_model_path ./gemma3-270m --adapter_path ./output/gemma3-270m-logo-lora --mode compare

注意：
    - 使用固定解码设置以确保公平对比。
    - 基座模型从 ModelScope 下载。
    - 微调模型加载 LoRA 适配器。
"""

import os
import sys
import json
import argparse
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import PeftModel

# 将 student_kit 加入路径以导入 reward
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward import compute_reward, average_scores, format_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── 参数 ──────────────────────────────────────────────────────────────────

@dataclass
class EvalArgs:
    base_model_path: str = "./gemma3-270m"
    adapter_path: Optional[str] = None
    mode: str = "compare"  # "base", "finetuned", "compare"
    valid_file: str = "../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl"
    output_file: str = "./results.json"
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    batch_size: int = 1
    seed: int = 42


# ─── 数据加载 ──────────────────────────────────────────────────────────────

def load_valid_data(file_path: str) -> List[Dict]:
    """加载验证集数据。"""
    examples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            examples.append(data)
    logger.info(f"Loaded {len(examples)} validation examples from {file_path}")
    return examples


def get_prompt(messages: List[Dict], tokenizer) -> str:
    """从 chat 格式的 messages 中提取 user 提示词。"""
    system_content = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user_content = messages[1]["content"]

    conversation = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt


def get_target_svg(messages: List[Dict]) -> str:
    """获取目标 SVG（ground truth）。"""
    return messages[2]["content"]


def get_user_prompt_text(messages: List[Dict]) -> str:
    """获取纯文本的用户提示词（用于 reward 的关键词检查）。"""
    return messages[1]["content"]


# ─── 生成函数 ──────────────────────────────────────────────────────────────

def generate_svg(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
) -> str:
    """为给定的提示词生成 SVG。"""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 只保留生成的部分
    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # 清理：提取 SVG（如果有多余文本）
    svg_start = generated_text.find("<svg")
    svg_end = generated_text.rfind("</svg>")
    if svg_start >= 0 and svg_end >= 0:
        return generated_text[svg_start:svg_end + len("</svg>")]

    # 没找到完整 SVG，返回原始输出
    return generated_text


# ─── 评估函数 ──────────────────────────────────────────────────────────────

def evaluate(
    args: EvalArgs,
    model,
    tokenizer,
    examples: List[Dict],
    model_name: str,
) -> List[Dict]:
    """对验证集评估模型并返回结果。"""
    results = []

    for i, ex in enumerate(examples):
        messages = ex["messages"]
        prompt = get_prompt(messages, tokenizer)
        user_prompt_text = get_user_prompt_text(messages)
        target_svg = get_target_svg(messages)

        logger.info(f"[{model_name}] Generating for sample {i + 1}/{len(examples)}...")
        generated_svg = generate_svg(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

        # 用 reward.py 打分
        reward_scores = compute_reward(generated_svg, prompt=user_prompt_text)
        target_reward = compute_reward(target_svg, prompt=user_prompt_text) if target_svg else None

        result = {
            "sample_id": i + 1,
            "model": model_name,
            "user_prompt": user_prompt_text[:200],  # 截断以节省空间
            "generated_svg": generated_svg,
            "target_svg": target_svg,
            "reward_scores": reward_scores,
            "target_reward_scores": target_reward,
        }
        results.append(result)

        logger.info(f"  -> Reward total: {reward_scores['total']:.4f} "
                     f"(target: {target_reward['total'] if target_reward else 'N/A':.4f})")

    return results


def save_results(
    base_results: Optional[List[Dict]],
    ft_results: Optional[List[Dict]],
    output_file: str,
):
    """保存评估结果到 JSON 文件。"""
    output = {}

    if base_results:
        base_avg = average_scores([r["reward_scores"] for r in base_results])
        output["base_model"] = {
            "name": "Gemma 3 270M (base)",
            "individual": base_results,
            "average_reward": base_avg,
        }

    if ft_results:
        ft_avg = average_scores([r["reward_scores"] for r in ft_results])
        output["finetuned_model"] = {
            "name": "Gemma 3 270M + LoRA",
            "individual": ft_results,
            "average_reward": ft_avg,
        }

    # 对比
    if base_results and ft_results:
        base_avg = average_scores([r["reward_scores"] for r in base_results])
        ft_avg = average_scores([r["reward_scores"] for r in ft_results])
        output["comparison"] = {
            "base_avg": base_avg,
            "finetuned_avg": ft_avg,
            "improvement": {
                k: ft_avg.get(k, 0) - base_avg.get(k, 0)
                for k in base_avg
            },
        }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to {output_file}")


# ─── 主函数 ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Self-evaluation for SVG logo generation")
    parser.add_argument("--base_model_path", default="./gemma3-270m", help="Base model path")
    parser.add_argument("--adapter_path", default=None, help="LoRA adapter path")
    parser.add_argument("--mode", default="compare",
                        choices=["base", "finetuned", "compare"],
                        help="Evaluation mode")
    parser.add_argument("--valid_file",
                        default="../logo-detailed-prompt-main/logo-detailed-prompt-main/valid.jsonl",
                        help="Validation data")
    parser.add_argument("--output_file", default="./results.json", help="Output file")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Max new tokens")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parsed = parser.parse_args()
    args = EvalArgs(
        base_model_path=parsed.base_model_path,
        adapter_path=parsed.adapter_path,
        mode=parsed.mode,
        valid_file=parsed.valid_file,
        output_file=parsed.output_file,
        max_new_tokens=parsed.max_new_tokens,
        temperature=parsed.temperature,
        seed=parsed.seed,
    )

    torch.manual_seed(args.seed)

    # 加载数据
    examples = load_valid_data(args.valid_file)

    # 加载 tokenizer
    logger.info(f"Loading tokenizer from {args.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_results = None
    ft_results = None

    # 基座模型评估
    if args.mode in ("base", "compare"):
        logger.info("=" * 60)
        logger.info("Evaluating BASE model...")
        logger.info("=" * 60)

        logger.info(f"Loading base model from {args.base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
            device_map="auto",
        )
        base_model.eval()

        base_results = evaluate(args, base_model, tokenizer, examples, "Gemma 3 270M (base)")
        base_avg = average_scores([r["reward_scores"] for r in base_results])
        logger.info(f"\nBase model average rewards:")
        for k, v in base_avg.items():
            logger.info(f"  {k}: {v:.4f}")

        # 释放显存
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 微调模型评估
    if args.mode in ("finetuned", "compare"):
        logger.info("=" * 60)
        logger.info("Evaluating FINETUNED model...")
        logger.info("=" * 60)

        if not args.adapter_path:
            logger.error("adapter_path is required for finetuned/compare mode")
            sys.exit(1)

        logger.info(f"Loading base model from {args.base_model_path}")
        ft_base = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
            device_map="auto",
        )

        logger.info(f"Loading LoRA adapter from {args.adapter_path}")
        ft_model = PeftModel.from_pretrained(ft_base, args.adapter_path)
        ft_model.eval()

        ft_results = evaluate(args, ft_model, tokenizer, examples, "Gemma 3 270M + LoRA")
        ft_avg = average_scores([r["reward_scores"] for r in ft_results])
        logger.info(f"\nFinetuned model average rewards:")
        for k, v in ft_avg.items():
            logger.info(f"  {k}: {v:.4f}")

        # 释放显存
        del ft_model
        del ft_base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存结果
    save_results(base_results, ft_results, args.output_file)

    # 打印对比摘要
    if base_results and ft_results:
        base_avg = average_scores([r["reward_scores"] for r in base_results])
        ft_avg = average_scores([r["reward_scores"] for r in ft_results])
        print("\n" + "=" * 60)
        print("COMPARISON SUMMARY: BASE vs FINETUNED")
        print("=" * 60)
        print(f"{'Metric':<25} {'Base':<12} {'Fine-tuned':<12} {'Δ':<12}")
        print("-" * 61)
        all_keys = list(base_avg.keys())
        for k in all_keys:
            b = base_avg.get(k, 0)
            f = ft_avg.get(k, 0)
            delta = f - b
            sign = "+" if delta > 0 else ""
            print(f"{k:<25} {b:<12.4f} {f:<12.4f} {sign}{delta:<12.4f}")
        print("=" * 60)


if __name__ == "__main__":
    main()
