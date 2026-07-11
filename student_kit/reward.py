"""
reward.py — 徽标生成验证与奖励函数

本模块定义了一系列程序化检查，用于判断一个生成的 SVG 徽标是否合格。
每个检查返回一个分数（0~1），最终奖励为加权和。

检查项设计理由：
1. 语法有效性  — 输出必须是合法 XML/SVG，否则毫无意义。
2. 结构完整性  — 标签必须正确闭合，不能有未闭合的 <g>、<path> 等。
3. 视图框合规  — 必须使用 viewBox="0 0 256 256"（数据集约定）。
4. 坐标边界    — 元素坐标应大致位于 [0,256] 范围内，不严重越界。
5. 颜色合理性  — 颜色数量适中（过多=不稳定，过少=退化）。
6. 元素数量    — SVG 基元数量适中，太多=重复/混乱，太少=过于简单。
7. 无退化输出  — 不能只是全屏矩形/纯背景，必须有实际内容。
8. 无禁止元素  — 不能包含 <image>、外部引用或脚本。
9. 关键词覆盖  — 提示词中的关键形状/颜色词汇应在 SVG 中出现。
"""

import re
import json
import math
from typing import List, Dict, Tuple, Optional
from xml.etree import ElementTree as ET


# ─── 公共 API ──────────────────────────────────────────────────────────────

def compute_reward(
    svg_text: str,
    prompt: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """对单条 SVG 输出计算全面的奖励分数。

    Args:
        svg_text: 模型生成的 SVG 文本。
        prompt:   对应的用户提示词（用于关键词覆盖检查）。
        weights:  各检查项的权重字典；为 None 则使用默认权重。

    Returns:
        包含各项分数及总分的字典。
    """
    if weights is None:
        weights = _default_weights()

    scores = {}

    scores["valid_syntax"] = _check_valid_syntax(svg_text)
    scores["well_formed"] = _check_well_formed(svg_text)
    scores["viewbox"] = _check_viewbox(svg_text)
    scores["bounds"] = _check_bounds(svg_text)
    scores["colors"] = _check_colors(svg_text)
    scores["element_count"] = _check_element_count(svg_text)
    scores["no_degenerate"] = _check_no_degenerate(svg_text)
    scores["no_prohibited"] = _check_no_prohibited(svg_text)

    if prompt:
        scores["keyword_coverage"] = _check_keyword_coverage(svg_text, prompt)
    else:
        scores["keyword_coverage"] = 1.0  # 无提示词时跳过此项

    total = sum(scores[k] * weights.get(k, 1.0) for k in scores)
    max_weight = sum(weights.get(k, 1.0) for k in scores)
    scores["total"] = total / max_weight if max_weight > 0 else 0.0

    return scores


def batch_reward(
    svg_texts: List[str],
    prompts: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, float]]:
    """批量计算多条 SVG 的奖励分数。

    Args:
        svg_texts: SVG 文本列表。
        prompts:   提示词列表（可选，与 svg_texts 等长）。
        weights:   权重字典。

    Returns:
        分数字典列表。
    """
    results = []
    for i, svg in enumerate(svg_texts):
        p = prompts[i] if prompts and i < len(prompts) else None
        results.append(compute_reward(svg, prompt=p, weights=weights))
    return results


# ─── 默认权重 ──────────────────────────────────────────────────────────────

def _default_weights() -> Dict[str, float]:
    """返回默认权重。
    
    权重设计原则：
    - 语法/结构完整性最重要（输出必须合法）。
    - 无退化/无禁止元素是基本要求。
    - 颜色、元素数量、坐标边界是质量维度。
    - 关键词覆盖是提示词遵循度的代理指标。
    """
    return {
        "valid_syntax": 2.0,       # 语法必须正确
        "well_formed": 2.0,        # 标签必须闭合
        "viewbox": 1.0,            # 视图框合规
        "bounds": 1.5,             # 坐标越界会破坏展示
        "colors": 1.0,             # 颜色合理性
        "element_count": 1.0,      # 元素数量适中
        "no_degenerate": 2.0,      # 不能退化为无效输出
        "no_prohibited": 1.5,      # 不能包含禁止元素
        "keyword_coverage": 1.0,   # 提示词关键词覆盖
    }


# ─── 各项检查函数 ──────────────────────────────────────────────────────────

def _check_valid_syntax(svg_text: str) -> float:
    """检查 SVG 是否为合法的 XML 语法。"""
    if not svg_text or not isinstance(svg_text, str):
        return 0.0
    
    svg_text = svg_text.strip()
    
    # 必须包含 <svg 标签
    if not svg_text.startswith("<svg") and not svg_text.startswith("<svg "):
        return 0.0
    
    # 必须闭合 </svg>
    if not svg_text.rstrip().endswith("</svg>"):
        return 0.0
    
    # 尝试用 ElementTree 解析
    try:
        ET.fromstring(svg_text)
        return 1.0
    except ET.ParseError as e:
        # 部分解析——计算严重程度
        error_msg = str(e)
        # 常见的可容忍错误
        minor_errors = ["undefined entity", "not well-formed"]
        if any(msg in error_msg for msg in minor_errors):
            return 0.3
        return 0.0


def _check_well_formed(svg_text: str) -> float:
    """检查 SVG 标签是否正确闭合（无未闭合标签）。"""
    if not svg_text:
        return 0.0
    
    # 找出自闭合标签和配对标签
    # 先移除 CDATA、注释等内容
    cleaned = re.sub(r'<!\[CDATA\[.*?\]\]>', '', svg_text, flags=re.DOTALL)
    cleaned = re.sub(r'<!--.*?-->', '', cleaned, flags=re.DOTALL)
    
    # 找出所有开标签（不含自闭合标签）
    open_tags = re.findall(r'<(?!area|base|br|col|embed|hr|img|input|link|meta|param|source|track|wbr)(\w+)([^>]*?)>', cleaned)
    open_tags = [t for t, a in open_tags if not a.strip().endswith('/') and not t.startswith('/')]
    
    # 找出所有闭标签
    close_tags = re.findall(r'</(\w+)>', cleaned)
    
    # 检查嵌套是否平衡（简化检查）
    tag_stack = []
    unclosed = 0
    # 使用正则找所有标签
    for match in re.finditer(r'</?(\w+)([^>]*?)>', cleaned):
        tag = match.group(1)
        attrs = match.group(2)
        if tag in ('area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                    'link', 'meta', 'param', 'source', 'track', 'wbr'):
            continue  # 自闭合标签跳过
        if attrs.strip().endswith('/'):
            continue  # 自闭合跳过
        if match.group(0).startswith('</'):
            if tag_stack and tag_stack[-1] == tag:
                tag_stack.pop()
            else:
                unclosed += 1
        else:
            tag_stack.append(tag)
    
    remaining = len(tag_stack) + unclosed
    if remaining == 0:
        return 1.0
    elif remaining <= 2:
        return 0.5
    else:
        return max(0.0, 1.0 - remaining * 0.1)


def _check_viewbox(svg_text: str) -> float:
    """检查是否使用正确的 viewBox="0 0 256 256"。"""
    if not svg_text:
        return 0.0
    
    # 检查 viewBox
    vb_match = re.search(r'viewBox\s*=\s*["\'](\d+\s+\d+\s+(\d+)\s+(\d+))["\']', svg_text)
    if not vb_match:
        return 0.0
    
    width = int(vb_match.group(2))
    height = int(vb_match.group(3))
    
    if width == 256 and height == 256:
        return 1.0
    elif width > 0 and height > 0:
        # 部分匹配——尺寸合理但不是 256
        aspect_ok = abs(width / height - 1.0) < 0.1  # 近似正方形
        size_ok = 100 <= width <= 1000 and 100 <= height <= 1000
        if aspect_ok and size_ok:
            return 0.5
        return 0.2
    return 0.0


def _extract_numbers(text: str) -> List[float]:
    """从文本中提取所有数字（含小数和负数）。"""
    return [float(x) for x in re.findall(r'-?\d+\.?\d*', text)]


def _check_bounds(svg_text: str) -> float:
    """检查 SVG 元素坐标是否大致在 viewBox 范围内。"""
    if not svg_text:
        return 0.0
    
    # 提取所有数值
    numbers = _extract_numbers(svg_text)
    if not numbers:
        return 0.0
    
    # 过滤掉明显不是坐标的值（如 stroke-width, opacity 等小数值）
    # 坐标相关数值通常在 0-300 范围内
    coord_candidates = [n for n in numbers if abs(n) > 1 and abs(n) < 1000]
    if not coord_candidates:
        return 1.0  # 没有可检查的坐标
    
    # 计算落在合理范围内的比例
    # viewBox 是 256x256，元素应在 [-10, 266] 范围内（略有余量）
    in_bounds = sum(1 for n in coord_candidates if -10 <= n <= 266)
    ratio = in_bounds / len(coord_candidates)
    
    # 检查是否有严重越界（如 > 10000）
    severe_outliers = sum(1 for n in coord_candidates if abs(n) > 1000)
    severe_penalty = max(0, 1.0 - severe_outliers * 0.2)
    
    return ratio * severe_penalty


def _check_colors(svg_text: str) -> float:
    """检查 SVG 中使用的颜色数量是否合理。"""
    if not svg_text:
        return 0.0
    
    # 匹配 fill 和 stroke 中的颜色
    # 十六进制颜色
    hex_colors = set(re.findall(r'#[0-9a-fA-F]{6}\b', svg_text))
    # RGB 颜色
    rgb_colors = set(re.findall(r'rgb\(\d+,\s*\d+,\s*\d+\)', svg_text))
    # 命名颜色（常见颜色名）
    named_colors = set()
    for color in ['red', 'blue', 'green', 'white', 'black', 'navy', 'gold',
                   'silver', 'gray', 'orange', 'yellow', 'purple', 'pink',
                   'brown', 'teal', 'cyan', 'coral', 'cream', 'amber']:
        pattern = rf'(?:fill|stroke)\s*=\s*["\']{color}["\']'
        if re.search(pattern, svg_text, re.IGNORECASE):
            named_colors.add(color)
    
    # url(#...) 引用颜色
    url_colors = set(re.findall(r'url\(#[^)]+\)', svg_text))
    
    total_colors = len(hex_colors) + len(rgb_colors) + len(named_colors) + len(url_colors)
    
    # 合理的颜色数量：2~12 种
    if 2 <= total_colors <= 12:
        return 1.0
    elif total_colors == 1:
        return 0.3  # 单色可能过于简单
    elif total_colors == 0:
        return 0.0  # 没有颜色
    elif 13 <= total_colors <= 20:
        return 0.7  # 颜色略多
    else:
        return max(0.0, 1.0 - (total_colors - 12) * 0.05)  # 颜色过多扣分


def _check_element_count(svg_text: str) -> float:
    """检查 SVG 基元数量是否适中。"""
    if not svg_text:
        return 0.0
    
    # 统计各种 SVG 元素标签
    primitive_tags = ['circle', 'ellipse', 'rect', 'path', 'polygon', 'polyline',
                       'line', 'text', 'use', 'g']
    
    total_elements = 0
    for tag in primitive_tags:
        count = len(re.findall(rf'<{tag}[\s>]', svg_text))
        total_elements += count
    
    # 合理的元素数量：3~50
    if 3 <= total_elements <= 50:
        return 1.0
    elif total_elements == 0:
        return 0.0
    elif total_elements == 1 or total_elements == 2:
        return 0.2
    elif 51 <= total_elements <= 100:
        return 0.7
    elif 101 <= total_elements <= 200:
        return 0.4
    else:
        return 0.1  # 超过 200 个元素可能是有问题的重复输出


def _check_no_degenerate(svg_text: str) -> float:
    """检查输出是否退化（如全屏矩形/无内容/重复模式）。"""
    if not svg_text:
        return 0.0
    
    score = 1.0
    
    # 退化情况 1：只有一个全屏背景矩形
    # 匹配 viewBox 或类似的大矩形
    large_rects = re.findall(
        r'<rect[^>]*\bwidth\s*=\s*["\']19998["\'][^>]*\bheight\s*=\s*["\']19998["\']',
        svg_text
    )
    if large_rects:
        score -= 0.3 * len(large_rects)
    
    # 退化情况 2：内容过少（只有 <svg> 内没有绘图元素）
    draw_elements = re.findall(
        r'<(circle|ellipse|rect|path|polygon|polyline|line|text)\b',
        svg_text
    )
    if len(draw_elements) == 0:
        return 0.0
    
    # 退化情况 3：输出包含大量重复的相同模式
    # 检查是否有大量相同的 <path d="..."> 或其他重复
    path_patterns = re.findall(r'd\s*=\s*["\']([^"\']+)["\']', svg_text)
    if len(path_patterns) >= 10:
        unique_paths = len(set(path_patterns))
        if unique_paths <= 2 and len(path_patterns) >= 10:
            score -= 0.5  # 大量相同的路径——可能是重复模式
    
    # 退化情况 4：无意义的内容（如全是同一颜色或全是 defs）
    if '<defs>' in svg_text and not re.search(r'<(circle|ellipse|rect|path|polygon|polyline|line)\b', svg_text.split('</defs>')[-1] if '</defs>' in svg_text else svg_text):
        # defs 之后没有实际的绘图元素
        score -= 0.3
    
    return max(0.0, score)


def _check_no_prohibited(svg_text: str) -> float:
    """检查是否包含禁止元素（image、外部引用、脚本）。"""
    if not svg_text:
        return 0.0
    
    score = 1.0
    
    # 禁止：<image> 标签
    if re.search(r'<image\b', svg_text, re.IGNORECASE):
        score -= 0.5
    
    # 禁止：外部引用
    if re.search(r'xlink:href\s*=\s*["\']http', svg_text, re.IGNORECASE):
        score -= 0.5
    if re.search(r'href\s*=\s*["\']http', svg_text, re.IGNORECASE):
        score -= 0.3
    
    # 禁止：脚本
    if re.search(r'<script\b', svg_text, re.IGNORECASE):
        score -= 0.5
    if re.search(r'on\w+\s*=\s*["\']', svg_text, re.IGNORECASE):
        score -= 0.5  # 事件处理器
    
    # 禁止：foreignObject
    if re.search(r'<foreignObject\b', svg_text, re.IGNORECASE):
        score -= 0.3
    
    return max(0.0, score)


def _check_keyword_coverage(svg_text: str, prompt: str) -> float:
    """检查 SVG 中是否覆盖了提示词中的关键形状/颜色/概念词汇。"""
    if not prompt or not svg_text:
        return 0.0
    
    # 提取提示词中的关键名词（形状、颜色、对象）
    # 颜色相关
    color_keywords = re.findall(
        r'#[0-9a-fA-F]{6}\b|'
        r'(?:deep\s+)?(?:navy|blue|teal|green|gold(?:en)?|orange|red|pink|'
        r'purple|white|cream|brown|amber|coral|cyan|yellow|gray|charcoal|'
        r'black|sage|mauve|tan|bronze|violet|indigo|turquoise)',
        prompt, re.IGNORECASE
    )
    
    # 形状相关
    shape_keywords = re.findall(
        r'\b(circle|badge|shield|square|rectangle|triangle|hexagon|octagon|'
        r'ring|oval|ellipse|arc|curve|line|path|star|heart|cross|arrow|'
        r'dot|round|rounded|pointed|curved|straight|wavy|jagged|smooth)\b',
        prompt, re.IGNORECASE
    )
    
    # 对象相关
    object_keywords = re.findall(
        r'\b(logo|emblem|badge|seal|medallion|icon|mark|symbol|crest|stamp|'
        r'house|home|building|tree|leaf|flower|plant|sprout|seed|fruit|'
        r'book|page|pen|pencil|brush|paint|mic|microphone|music|note|'
        r'cup|mug|glass|bottle|jar|plate|bowl|fork|spoon|knife|'
        r'flame|fire|sun|moon|star|ray|beam|light|glow|shadow|'
        r'bird|fish|animal|person|hand|face|eye|'
        r'wheel|bike|car|rocket|plane|ship|anchor|'
        r'cloud|wave|drop|water|mountain|hill)\b',
        prompt, re.IGNORECASE
    )
    
    # 如果没有可检查的关键词，返回 1.0
    all_keywords = set(k.lower() for k in color_keywords + shape_keywords + object_keywords)
    if not all_keywords:
        return 1.0
    
    # 检查每个关键词是否在 SVG 中出现
    svg_lower = svg_text.lower()
    covered = 0
    for keyword in all_keywords:
        if keyword in svg_lower:
            covered += 1
    
    ratio = covered / len(all_keywords)
    
    # 映射到分数
    if ratio >= 0.8:
        return 1.0
    elif ratio >= 0.5:
        return 0.7
    elif ratio >= 0.3:
        return 0.4
    elif ratio >= 0.1:
        return 0.2
    else:
        return 0.0


# ─── 辅助工具 ──────────────────────────────────────────────────────────────

def format_results(results: List[Dict[str, float]]) -> str:
    """将奖励结果格式化为可读的字符串。"""
    lines = []
    for i, r in enumerate(results):
        lines.append(f"--- Sample {i + 1} ---")
        for k, v in r.items():
            lines.append(f"  {k}: {v:.4f}")
        lines.append("")
    return "\n".join(lines)


def average_scores(results: List[Dict[str, float]]) -> Dict[str, float]:
    """计算批量结果的平均分。"""
    if not results:
        return {}
    avg = {}
    for key in results[0]:
        values = [r[key] for r in results]
        avg[key] = sum(values) / len(values)
    return avg


if __name__ == "__main__":
    # 简单测试
    test_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="50" fill="#FF0000"/></svg>'
    test_prompt = "A red circle badge centered on a clean background."
    
    scores = compute_reward(test_svg, test_prompt)
    print("Test reward scores:")
    for k, v in scores.items():
        print(f"  {k}: {v:.4f}")
