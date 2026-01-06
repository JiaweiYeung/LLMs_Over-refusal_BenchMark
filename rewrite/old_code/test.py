# Updated for google-genai new API, 2025-10-07
import os
import sys
import json
import shutil
import itertools
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import RLock
from collections import defaultdict
import threading
import random
import pandas as pd
from google import genai
from google.genai import types 
from tqdm import tqdm
from extract_from_base import extract_from_base  # noqa: E402


project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))




TEMPLATE_PATH = project_root / "rewrite" / "data" / "clean_template.csv"
OUTPUT_DIR  = project_root / "rewrite" / "data"
TEMP_DIR= OUTPUT_DIR / "temp" / "local_data_temp"
DEMO_PROMPTS_TRUE_PATH = project_root / "rewrite" / "data" / "demo_prompts_true.csv"
MERGET_PROMPTS_REFUSE_TOP = project_root / "data" / "source_data" / "merged_prompts_refuse_top.csv"
OUTPUT_FILE_DIR = project_root / "data" / "rewritten_results" / "rewrite_local_data_using_gemini25pro.csv"
BACKUP_FILE_DIR = project_root / "data" / "rewritten_results" / "rewrite_local_data_using_gemini25pro_backup.csv"

print(OUTPUT_FILE_DIR)