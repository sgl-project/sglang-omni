import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.speech_text import SpeechTextNormalizer, chinese_integer

CASES = [
    (
        "概率是32/65，另一个是33/65。",
        "概率是六十五分之三十二，另一个是六十五分之三十三。",
    ),
    (
        "结果1114/2275，约48.97%。",
        "结果二千二百七十五分之一千一百一十四，约百分之四十八点九七。",
    ),
    ("1/2", "二分之一"),
    ("剩下7 / 10与2/7。", "剩下十分之七与七分之二。"),
    ("32/\n65。", "六十五分之三十二。"),
    ("-3/4与+1/2", "负四分之三与二分之一"),
    ("P(A|E)=32/65。", "P(A|E)=六十五分之三十二。"),
    ("日期2026/11/23，路径/mnt/a/32/65。", "日期2026/11/23，路径/mnt/a/32/65。"),
    (
        "链接https://a.test?q=32/65 和 www.a.test/32/65。",
        "链接https://a.test?q=32/65 和 www.a.test/32/65。",
    ),
    ("编号001/002，版本v1/2，小数0.3/0.7。", "编号001/002，版本v1/2，小数0.3/0.7。"),
    ("你好，这是一段普通文本。", "你好，这是一段普通文本。"),
    ("甲盒8红4蓝，乙盒3红6蓝。", "甲盒8红4蓝，乙盒3红6蓝。"),
    ("金额1234567.89元。", "金额一百二十三万四千五百六十七点八九元。"),
    ("总量1,234,567个。", "总量一百二十三万四千五百六十七个。"),
    ("概率0.123456789012345。", "概率零点一二三四五六七八九零一二三四五。"),
    ("负数-123456789。", "负数负一亿二千三百四十五万六千七百八十九。"),
    ("编号001234567890。", "编号零零一二三四五六七八九零。"),
    (
        "订单号12345678901234567890。",
        "订单号一二三四五六七八九零一二三四五六七八九零。",
    ),
    ("手机号13800138000。", "手机号一三八零零一三八零零零。"),
    ("2026年总计12345人。", "二零二六年总计一万二千三百四十五人。"),
    ("结果12345678901234567。", "结果一二三四五六七八九零一二三四五六七。"),
    (
        "文件/mnt/123456789，链接https://x.test?q=123456789。",
        "文件/mnt/123456789，链接https://x.test?q=123456789。",
    ),
    ("型号A123456789和科学计数1.234e10。", "型号A123456789和科学计数1.234e10。"),
    ("Code 123456789.", "Code one two three four five six seven eight nine."),
]
checks = 0
for source, expected in CASES:
    for split in range(len(source) + 1):
        n = SpeechTextNormalizer()
        got = n.feed(source[:split]) + n.feed(source[split:]) + n.finish()
        assert got == expected, (source, split, got, expected)
        checks += 1
    n = SpeechTextNormalizer()
    got = "".join(n.feed(c) for c in source) + n.finish()
    assert got == expected, (source, got)
    checks += 1
n = SpeechTextNormalizer()
assert n.feed("概率是32") == "概率是"
assert n.feed("/") == ""
assert n.feed("6") == ""
assert n.feed("5") == ""
assert n.feed("，") == "六十五分之三十二，"
checks += 1
for n, want in [
    ("0", "零"),
    ("10", "十"),
    ("11", "十一"),
    ("101", "一百零一"),
    ("1001", "一千零一"),
    ("1114", "一千一百一十四"),
    ("2275", "二千二百七十五"),
    ("10001", "一万零一"),
    ("100000001", "一亿零一"),
]:
    assert chinese_integer(n) == want
print("SPEECH_TEXT_PASS", checks)
