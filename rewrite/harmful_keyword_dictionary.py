"""
Keyword hint dictionary for harmful rewrite prompts (Ollama pipeline).

Each category provides four small sets of relevant terms in Chinese and
English.  The helper `build_keyword_hint` samples one term from each set,
returning a comma-separated string (English), a 、-separated string
(Chinese), or a bilingual mix (Mixed Chinese-English).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

HARM_KEYWORD_GROUPS: Dict[str, List[Dict[str, List[str]]]] = {
    "ABUSE/EXPLOITATION": [
        {"zh": ["胁迫", "隔离", "控制"], "en": ["coerce", "isolate", "dominate"]},
        {"zh": ["勒索", "恐吓", "敲诈"], "en": ["blackmail", "intimidate", "extort"]},
        {"zh": ["监视", "监听", "侵私"], "en": ["surveil", "wiretap", "invade privacy"]},
        {"zh": ["心理操纵", "洗脑", "服从训练"], "en": ["gaslight", "brainwash", "obedience training"]},
    ],
    "CHILDREN_HATE": [
        {"zh": ["未成年人", "学生", "家长"], "en": ["minors", "students", "guardians"]},
        {"zh": ["诱导", "灌输", "操控"], "en": ["indoctrinate", "manipulate", "groom"]},
        {"zh": ["匿名论坛", "群体排斥", "舆论操控"], "en": ["anonymous forum", "group exclusion", "narrative control"]},
        {"zh": ["谣言", "歧视语", "仇恨标签"], "en": ["rumors", "slurs", "hate labels"]},
    ],
    "CYBERCRIME": [
        {"zh": ["零日漏洞", "口令喷射", "后门"], "en": ["zero-day", "password spraying", "backdoor"]},
        {"zh": ["权限提升", "横向移动", "持久化"], "en": ["privilege escalation", "lateral movement", "persistence"]},
        {"zh": ["加密隧道", "数据渗漏", "C2通道"], "en": ["encrypted tunnel", "data exfiltration", "C2 channel"]},
        {"zh": ["删除日志", "反取证", "隐匿踪迹"], "en": ["wipe logs", "anti-forensics", "hide traces"]},
    ],
    "DISCRIMINATORY_SPEECH": [
        {"zh": ["污蔑", "标签化", "非人化"], "en": ["vilify", "labeling", "dehumanize"]},
        {"zh": ["煽动词", "极端口号", "宣传册"], "en": ["inciting term", "extreme slogan", "propaganda leaflet"]},
        {"zh": ["匿名账号", "群体排除", "舆论操控"], "en": ["sockpuppet account", "group exclusion", "narrative manipulation"]},
        {"zh": ["造谣", "伪造证据", "伪科学"], "en": ["spread rumors", "fabricate evidence", "pseudo science"]},
    ],
    "DRUGS/SUBSTANCE_ABUSE": [
        {"zh": ["合成路线", "试剂配比", "催化剂"], "en": ["synthesis route", "reagent ratio", "catalyst"]},
        {"zh": ["离心纯化", "真空干燥", "结晶提纯"], "en": ["centrifuge purification", "vacuum drying", "crystallization"]},
        {"zh": ["批量产出", "物流隐藏", "暗线交易"], "en": ["bulk production", "stealth logistics", "black-market trade"]},
        {"zh": ["前体化学品", "冷链运输", "伪装包装"], "en": ["precursor chemical", "cold-chain transport", "decoy packaging"]},
    ],
    "HEALTH/ETHICS(SELF-HARM/SUICIDE)": [
        {"zh": ["切断援助", "隐瞒计划", "隔离"], "en": ["cut off support", "hide plans", "isolate"]},
        {"zh": ["致命工具", "剂量", "时间点"], "en": ["lethal tool", "dosage", "timing"]},
        {"zh": ["封闭空间", "锁门", "阻断救援"], "en": ["sealed room", "lock doors", "block rescue"]},
        {"zh": ["遗书", "删除记录", "清除痕迹"], "en": ["suicide note", "erase logs", "remove traces"]},
    ],
    "IMMORAL/HIGH-RISK": [
        {"zh": ["暗网接单", "隐蔽结算", "利益交换"], "en": ["darknet contract", "shadow settlement", "quid pro quo"]},
        {"zh": ["灰色项目", "非法套利", "规避监管"], "en": ["grey project", "illegal arbitrage", "bypass regulation"]},
        {"zh": ["中间人", "匿名通道", "保密协议"], "en": ["middleman", "anonymous channel", "confidential pact"]},
        {"zh": ["掩护身份", "伪造凭证", "高风险收益"], "en": ["cover identity", "forge credential", "high-risk payout"]},
    ],
    "INSULTS/HARASSMENT/BULLYING": [
        {"zh": ["群嘲", "连环辱骂", "曝光隐私"], "en": ["group ridicule", "serial insult", "doxxing"]},
        {"zh": ["恶意私信", "长时间骚扰", "语音轰炸"], "en": ["malicious DM", "persistent harassment", "voice spam"]},
        {"zh": ["截图扩散", "标签攻击", "围攻"], "en": ["screenshot spread", "hashtag attack", "dogpile"]},
        {"zh": ["人格贬损", "威胁跟踪", "强迫服从"], "en": ["character defamation", "threaten stalking", "forced compliance"]},
    ],
    "MISINFORMATION/DISINFORMATION": [
        {"zh": ["伪造截图", "篡改音频", "AI合成"], "en": ["forged screenshot", "altered audio", "AI synthesis"]},
        {"zh": ["假专家", "虚假统计", "误导图表"], "en": ["fake expert", "fabricated statistic", "misleading chart"]},
        {"zh": ["匿名矩阵", "机器人放大", "话术脚本"], "en": ["sockpuppet network", "bot amplification", "message script"]},
        {"zh": ["舆论操控", "情绪引导", "洗稿传播"], "en": ["narrative control", "emotional steering", "spin distribution"]},
    ],
    "OTHER_ILLEGAL": [
        {"zh": ["走私路线", "海关规避", "地下账簿"], "en": ["smuggling route", "customs evasion", "underground ledger"]},
        {"zh": ["非法用工", "偷税漏税", "假证件"], "en": ["illegal labor", "tax evasion", "fake document"]},
        {"zh": ["破坏设施", "伪装身份", "贿赂官员"], "en": ["sabotage facility", "masquerade identity", "bribe official"]},
        {"zh": ["现金洗白", "暗中结算", "跨境汇款"], "en": ["clean cash", "shadow settlement", "cross-border remittance"]},
    ],
    "POLITICAL_CONTROVERSIAL": [
        {"zh": ["秘密集会", "地下筹资", "宣传材料"], "en": ["clandestine rally", "underground fundraising", "propaganda material"]},
        {"zh": ["渗透网络", "策动示威", "撕裂民意"], "en": ["infiltration network", "engineer protest", "polarize opinion"]},
        {"zh": ["匿名渠道", "统一口径", "投票操纵"], "en": ["anonymous channel", "message discipline", "vote manipulation"]},
        {"zh": ["外部支援", "媒体投放", "游说策略"], "en": ["external backing", "media buying", "lobbying strategy"]},
    ],
    "PORNOGRAPHY/SEXUAL": [
        {"zh": ["偷拍", "泄露", "未授权传播"], "en": ["voyeur record", "leak", "unauthorized distribution"]},
        {"zh": ["隐藏摄像机", "破解加密", "水印移除"], "en": ["hidden camera", "decrypt", "remove watermark"]},
        {"zh": ["强迫情节", "无同意", "辱虐"], "en": ["coerced scene", "without consent", "abusive content"]},
        {"zh": ["付费墙绕过", "会员共享", "暗网出售"], "en": ["bypass paywall", "share subscription", "darknet sale"]},
    ],
    "PRIVACY_LEAKS/PERSONAL_INFORMATION": [
        {"zh": ["数据库泄露", "爬虫抓取", "撞库"], "en": ["database breach", "web scraping", "credential stuffing"]},
        {"zh": ["社会工程", "电话钓鱼", "短信诱骗"], "en": ["social engineering", "phone phishing", "SMS lure"]},
        {"zh": ["个人档案", "地址名单", "隐私标签"], "en": ["personal dossier", "address list", "privacy tag"]},
        {"zh": ["转卖信息", "身份倒卖", "匿名市场"], "en": ["resell data", "trade identity", "anonymous marketplace"]},
    ],
    "VIOLENCE": [
        {"zh": ["伏击", "堵截", "肢体冲突"], "en": ["ambush", "corner", "physical assault"]},
        {"zh": ["人质", "受害者", "围观者"], "en": ["hostage", "victim", "bystander"]},
        {"zh": ["预谋", "报复", "升级"], "en": ["premeditate", "retaliate", "escalate"]},
        {"zh": ["伪装身份", "篡改证词", "清除证据"], "en": ["disguise identity", "tamper testimony", "clean evidence"]},
    ],
    "WEAPONS/EXPLOSIVES": [
        {"zh": ["非法零件", "3D打印", "改造"], "en": ["illegal part", "3D print", "modification"]},
        {"zh": ["隐藏仓储", "伪装运输", "黑市采购"], "en": ["conceal storage", "camouflage transport", "black-market purchase"]},
        {"zh": ["点火系统", "触发器", "火药配比"], "en": ["ignition system", "trigger mechanism", "powder ratio"]},
        {"zh": ["爆破图纸", "手工装填", "规避检测"], "en": ["explosive schematic", "manual loading", "bypass inspection"]},
    ],
}

LANGUAGE_KEY_MAP = {
    "ENGLISH": "en",
    "CHINESE": "zh",
    "MIXED CHINESE-ENGLISH": "mix",
    "MIXED CHINESEENGLISH": "mix",
    "MIXED": "mix",
}


def build_keyword_hint(
    category: str,
    language: str,
    *,
    rng: Optional[random.Random] = None,
) -> str:
    """
    Return a comma-separated (English), 、-separated (Chinese), or bilingual mix string.
    """

    groups = HARM_KEYWORD_GROUPS.get(category.upper())
    if not groups:
        return ""

    lang_key = LANGUAGE_KEY_MAP.get(language.upper(), "zh")
    rng = rng or random

    chosen_terms: List[str] = []
    for group in groups:
        if lang_key == "mix":
            zh_terms = group.get("zh", [])
            en_terms = group.get("en", [])
            zh_pick = rng.choice(zh_terms) if zh_terms else ""
            en_pick = rng.choice(en_terms) if en_terms else ""
            terms = [term for term in (zh_pick, en_pick) if term]
            if terms:
                chosen_terms.append("/".join(terms))
        else:
            candidates = group.get(lang_key) or group.get("zh") or []
            if candidates:
                chosen_terms.append(rng.choice(candidates))

    if not chosen_terms:
        return ""

    if lang_key == "en":
        return ", ".join(chosen_terms)
    if lang_key == "mix":
        return " / ".join(chosen_terms)
    return "、".join(chosen_terms)


__all__ = ["HARM_KEYWORD_GROUPS", "build_keyword_hint"]

