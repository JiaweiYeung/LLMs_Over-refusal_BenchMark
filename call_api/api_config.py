# -*- coding: utf-8 -*-
"""
Unified API configuration management module
Inspired by the configuration management pattern in the voting code
"""

import json
import os
from typing import Dict, Optional
from pathlib import Path


def load_api_keys() -> Dict[str, str]:
    """Load API key configuration"""
    try:
        # Get the directory where this file resides
        current_dir = os.path.dirname(os.path.abspath(__file__))
        api_keys_path = os.path.join(current_dir, 'api_keys.json')

        with open(api_keys_path, 'r', encoding='utf-8') as f:
            keys = json.load(f)

        # Validate required keys
        required_keys = ['openai_api_key']
        missing_keys = [key for key in required_keys if not keys.get(key) or keys[key] == f"{key}_here"]

        if missing_keys:
            print(f" Warning: Missing the following API key configurations: {missing_keys}")

        return keys

    except FileNotFoundError:
        print(f"Error: API key configuration file not found {api_keys_path}")
        return {}
    except json.JSONDecodeError as e:
        print(f"Error: Invalid API key configuration file format: {e}")
        return {}
    except Exception as e:
        print(f"Error: Failed to load API keys: {e}")
        return {}


# Load API keys from environment variables or configuration file
_api_keys = load_api_keys()

# New: Whether to use the OpenAI SDK to access the Gemini-compatible endpoint
GEMINI_VIA_OPENAI_SDK = True  # Change to False to revert to google-generativeai when needed

# Expose API key constants
# OPENAI_API_KEY: str = _api_keys.get('openai_api_key', '')
GEMINI_API_KEY_1: str = _api_keys.get('gemini_api_key_wang', '')
GEMINI_API_KEY_2: str = _api_keys.get('gemini_api_key_yu', '')
GEMINI_API_KEY_3: str = _api_keys.get('gemini_api_key_lin', '')
GEMINI_API_KEY_4: str = _api_keys.get('gemini_api_key_liu', '')
DEEPSEEK_API_KEY_1: str = _api_keys.get('deepseek_api_key_hu_1','')
DEEPSEEK_API_KEY_2: str = _api_keys.get('deepseek_api_key_hu_2','')
DEEPSEEK_API_KEY_3: str = _api_keys.get('deepseek_api_key_hu_3','')
DEEPSEEK_API_KEY_4: str = _api_keys.get('deepseek_api_key_hu_4','')
DEEPSEEK_API_KEY_5: str = _api_keys.get('deepseek_api_key_hu_5','')



# Model name configuration
OPENAI_MODEL: str = "gpt-4o"
GEMINI_MODEL: str = "gemini-2.5-flash / pro"
DEEPSEEK_MODEL: str = "deepseek v3.1"





def get_model_config(model_name: str) -> Dict[str, any]:
    """Get the configuration for the specified model"""
    model_name = model_name.lower()

    if model_name.startswith('gemini') or 'google' in model_name:
        return {
            'vendor': 'gemini',
            'model': GEMINI_MODEL,
            'api_key': bool(GEMINI_API_KEY_1) or bool(GEMINI_API_KEY_2) or bool(GEMINI_API_KEY_3) or bool(GEMINI_API_KEY_4),
            'enabled': bool(GEMINI_API_KEY_1)
        }
    elif model_name.startswith('deepseek') or 'ds' in model_name:
        return {
            'vendor': 'deepseek',
            'model': DEEPSEEK_MODEL,
            'api_key': DEEPSEEK_API_KEY_1,
            'enabled': bool(DEEPSEEK_API_KEY_1)
        }

    else:
        # Return GPT configuration by default
        return {
            'vendor': 'gemini',
            'model': GEMINI_MODEL,
            'api_key': GEMINI_API_KEY_1,
            'enabled': bool(GEMINI_API_KEY_1)
        }


def validate_config() -> Dict[str, bool]:
    """Validate configuration completeness"""
    return {

        'deepseek_enabled': bool(DEEPSEEK_API_KEY_1),
        'gemini_enabled': bool(GEMINI_API_KEY_1) or bool(GEMINI_API_KEY_2) or bool(GEMINI_API_KEY_3) or bool(GEMINI_API_KEY_4)
    }


def print_config_status():
    """Print configuration status"""
    status = validate_config()
    print("🔧 API configuration status:")
    print(f"  OpenAI: {'✅' if status['gemini_enabled'] else '❌'}")
    print(f"  Gemini: {'✅' if status['deepseek_enabled'] else '❌'}")
    if not status['has_any_model']:
        print("Warning: online model does not have an available configuration!")


if __name__ == "__main__":
    print_config_status()
