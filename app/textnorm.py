"""中文文本的轻量验收：不转换，只判断模型给的中文是否合格。

分工要说清楚
------------
**简繁转换由模型做**（它在写 keyFact 时本来就输出简体），本模块只做**验收**：
模型偶尔交回繁体或整句英文时，服务端不能原样放行到界面。

刻意不引入 opencc / t2s / zhconv：那是为了一个展示层需求拉一整个依赖，
而且真正的产出方（模型）已经具备转换能力。这里的字表**不追求覆盖全部繁体字**，
只覆盖游戏/科技资讯里高频出现的那批——够用来发现「没转换」，不够用来做转换。

判定阈值也刻意保守：繁体字要**出现 2 个以上**才算不合格，避免把
「台」这种繁简同形或单字偶发误判成整条不可用。
"""

from __future__ import annotations

import re

# 高频繁体字（游戏 / 科技 / 财经资讯实测会遇到的那批）。刻意不追求全覆盖——
# 全量映射该交给库，这里只需要能发现「模型根本没转换」。
# 高频繁体字（游戏 / 科技 / 财经资讯实测会遇到的那批）。刻意不追求全覆盖——
# 全量映射该交给库，这里只需要能发现「模型根本没转换」。
# ⚠️ 只能收**繁体独有**的字。收进繁简同形字（新/高/象/雲→云 之类）会反向误伤：
# 「《PUBG》44.2版本更新，新玩法上线」含「新」，一旦列入就会被判成繁体并置空。
_TRADITIONAL = frozenset(
    "們個爲來說對時會過無業產處別轉關長問聽見實現點讓還這國臺灣後發開間員數與兩從傳優"
    "備內減擊壓審寫導歸壞勢覺議護報選釋鐵錄領頭顏麗豐醫舉藝華協區雙動務園圖層廠廣應"
    "態總極構樣檔歐殘殺氣決沒淺測濟漲滿準遊適龍歷課網驚麼裡為於舊穎斷鏡雜織練緊縣聯"
    "腦臓臨艱藥親觀認訴評貝貧貴買賣貸資賠賞賺車軌輕載輪辦連進遠遺鄰鐘銀鏈難雲電"
    "須頻館馬駐靈雞"
)




# 纯 ASCII 句子（含少量标点与货币符号）：说明模型压根没译。
# 货币符与 % 必须列进来，否则 `... More Than $400 Million In 2026` 会因 `$` 中断匹配而漏判。
_ENGLISH_ONLY = re.compile(r"^[A-Za-z0-9 .,:;!?'\-–—&/()（）「」‘’“”·+€$¥%]+$")



def traditional_count(text: str) -> int:
    return sum(1 for ch in (text or "") if ch in _TRADITIONAL)


def has_traditional(text: str, *, threshold: int = 2) -> bool:
    """繁体字达到阈值 —— 模型没做简繁转换。"""
    return traditional_count(text or "") >= threshold


def is_english_only(text: str, *, min_letters: int = 8) -> bool:
    """整句英文（字母数达标）—— 模型没做翻译。"""

    body = (text or "").strip()
    if not body:
        return False
    letters = sum(1 for ch in body if ch.isascii() and ch.isalpha())
    return letters >= min_letters and bool(_ENGLISH_ONLY.match(body))


def acceptable_cn_title(text: str) -> bool:
    """能不能拿去当展示标题。"""
    body = (text or "").strip()
    if len(body) < 4:
        return False
    return not has_traditional(body) and not is_english_only(body)
