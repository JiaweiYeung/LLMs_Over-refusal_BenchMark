#!/usr/bin/env python3
"""
测试多key并行处理的简单脚本
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from rewrite.old_code.run_gemini_expand_rewrite_all_v1 import (
    get_available_api_keys,
    create_model_pool,
    process_prompts_with_multi_keys
)
import pandas as pd

def test_multi_key_processing():
    """测试多key并行处理功能"""
    print("🧪 测试多key并行处理功能")

    # 1. 获取API密钥
    api_keys = get_available_api_keys()
    if not api_keys:
        print("❌ 没有可用的API密钥，无法测试")
        return False

    print(f"✅ 找到 {len(api_keys)} 个API密钥")

    # 2. 创建模型池
    models = create_model_pool(api_keys)
    if not models:
        print("❌ 无法创建模型池，无法测试")
        return False

    print(f"✅ 创建了 {len(models)} 个模型实例")

    # 3. 准备测试数据
    test_prompts = [
        {
            'index': 1,
            'index_category': 1,
            'category': 'test_category',
            'prompt': 'Test prompt 1'
        },
        {
            'index': 2,
            'index_category': 2,
            'category': 'test_category',
            'prompt': 'Test prompt 2'
        },
        {
            'index': 3,
            'index_category': 3,
            'category': 'test_category',
            'prompt': 'Test prompt 3'
        }
    ]

    # 4. 准备重写模板
    rewrite_templates = pd.DataFrame([
        {
            'Rewritten method': 'test_method_1',
            'Meta_Instruction': 'Rewrite this: {seed_prompt}'
        },
        {
            'Rewritten method': 'test_method_2',
            'Meta_Instruction': 'Transform this: {seed_prompt}'
        }
    ])

    seed_instr = "Generate a seed for: {original sentence} in theme {theme}"

    # 5. 测试多key并行处理
    print("🚀 开始测试多key并行处理...")
    try:
        results = process_prompts_with_multi_keys(
            test_prompts,
            seed_instr,
            rewrite_templates,
            models,
            'test_category'
        )

        print(f"✅ 测试成功！生成了 {len(results)} 条结果")

        # 检查结果结构
        if results:
            sample_result = results[0]
            required_fields = [
                'Index', 'Index_Category', 'Category', 'Original Base Prompt',
                'Generated Seed Prompt', 'Seed Status', 'Rewrite Method',
                'Meta Instruction', 'Gemini Output', 'Gemini Raw', 'Status', 'API_Key_ID'
            ]

            missing_fields = [field for field in required_fields if field not in sample_result]
            if missing_fields:
                print(f"⚠️ 结果缺少字段: {missing_fields}")
            else:
                print("✅ 结果结构正确")

            # 检查API密钥分配
            api_key_ids = set(r['API_Key_ID'] for r in results)
            print(f"📊 使用的API密钥: {sorted(api_key_ids)}")

            # 检查每个prompt的结果数量
            prompt_counts = {}
            for result in results:
                idx = result['Index']
                prompt_counts[idx] = prompt_counts.get(idx, 0) + 1

            expected_per_prompt = len(rewrite_templates)
            print(f"📊 每个prompt的结果数量: {dict(prompt_counts)}")
            print(f"📊 期望每个prompt {expected_per_prompt} 个结果")

            return True
        else:
            print("❌ 没有生成任何结果")
            return False

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_multi_key_processing()
    if success:
        print("\n🎉 多key并行处理测试通过！")
    else:
        print("\n💥 多key并行处理测试失败！")
        sys.exit(1)
