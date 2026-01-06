# -*- coding: utf-8 -*-
"""
USYD-25S2-Capstone-CS62-2 Project
Main package initialization
"""

import sys
from pathlib import Path

# 确保项目根目录在Python路径中
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
