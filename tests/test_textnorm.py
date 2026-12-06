"""中文标题验收：繁体、整句英文必须拦得住，正常简体不能误伤。

用例全部取自 2026-12-06 候选池的**真实条目**——要防的就是这些实际漏到界面上的东西。
"""

from app.textnorm import (
    acceptable_cn_title,
    has_traditional,
    is_english_only,
    traditional_count,
)

# 实测漏到界面上的原标题（英文整句 / 繁体）
REJECTED = [
    "VALORANT Patch Notes 13.11",
    "Embark Studios apologizes for replacing esports casters with AI "
    "voices in now-deleted The Finals video",
    "BitCraft officially enters 1.0 on November 13, with monetization updates and an all-new world",
    "Gaming Platform Overwolf Paid In-Game Creators More Than $400 Million In 2026",
    "The Sandbox Studio Launches, Enabling Creators To Turn Concept "
    "Prototypes Into Published, Monetizable Multiplayer Games",
    "台灣玩家課金撐起全球半壁江山！《Pikmin Bloom》公告驚見「中國台灣」"
    "惹怒全網，社群掀大規模退坑與抵制潮",
]

# 模型已经写对的简体标题，绝不能误判
ACCEPTED = [
    "《皮克敏 Bloom》简中公告将台湾标为「中国台湾」，"
    "台湾玩家发起退坑与抵制课金",
    "《无畏契约》（VALORANT）13.11补丁要求12月11日起"
    "Ascendant及以上PC玩家开启TPM与SecureBoot",
    "游戏《GTA6》首日零售额37.9亿美元，创娱乐产业纪录！",
    "《PUBG》44.2版本更新，新玩法“爆破模式”上线",
    "11月游戏版号下发：212款产品过审，世纪华通B站灵犀均有斩获",
    "使用Unity制作的游戏：2026年11月回顾",
]


def test_rejects_real_english_and_traditional_titles():
    bad = [text for text in REJECTED if acceptable_cn_title(text)]
    assert not bad, f"验收放过了: {bad}"


def test_accepts_real_simplified_titles():
    bad = [text for text in ACCEPTED if not acceptable_cn_title(text)]
    assert not bad, f"验收误杀了正常简体标题: {bad}"


def test_traditional_detected_but_mixed_case_tolerated():
    """单个繁体字不判：阈值设 2，避免繁简同形字造成误伤。"""
    assert traditional_count("台灣人課金") >= 2
    assert has_traditional("台灣人課金")
    assert not has_traditional("台_one_char_灣")  # 2 个但整句英文，走另一条判定
    assert not has_traditional("关于台湾的报道")


def test_english_only_requires_enough_letters():
    """短英文（产品名、缩写）不该被当成「整句英文」误杀。"""
    assert is_english_only("Gaming Platform Overwolf Paid In-Game Creators")
    assert not is_english_only("GTA6")
    assert not is_english_only("《PUBG》更新上线")


def test_too_short_title_is_rejected():
    assert not acceptable_cn_title("更新")
    assert not acceptable_cn_title("")
