# -*- coding: utf-8 -*-
"""
Project Configuration Management
Centralized configuration for all modules
"""

import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 添加项目根目录到Python路径
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 模块路径
CALL_API_DIR = PROJECT_ROOT / "call_api"
REWRITE_DIR = PROJECT_ROOT / "rewrite"
VOTING_DIR = PROJECT_ROOT / "voting"
EXTRACT_DIR = PROJECT_ROOT / "extract"
CRAWLING_DIR = PROJECT_ROOT / "crawling_cleaning"

# 数据文件路径
MERGED_PROMPTS_PATH = EXTRACT_DIR / "merged_prompts.csv"
BASE_PROMPTS_PATH = EXTRACT_DIR / "base_prompts.csv"
REWRITTEN_OUTPUT_PATH = REWRITE_DIR / "rewritten_output.csv"
WEB_CRAWLING_DATASET_PATH = CRAWLING_DIR / "web_crawling_dataset.csv"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
