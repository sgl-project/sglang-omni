"""Keep source metadata in the internal audit only, never in user-facing fields."""

import re

# Preserve visible link labels and prose, including Chinese punctuation after URLs.
_MARKDOWN = re.compile(r"!?\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_REFDEF = re.compile(
    r"(?im)^[ \t]*\[[^\]\n]+\]:[ \t]*(?:<?(?:https?:|//|www\.))[^\n]*$"
)
_TAG = re.compile(r"(?is)</?(?:a|img|link|iframe|source|video|audio|embed)\b[^>]*>")
_URL = re.compile(
    r"(?i)(?:[a-z][a-z\d+.-]{1,16}://|(?<!:)//(?=[\w.-]+\.)|www\.|mailto:)"
    r"""[^\s<>"'，。；！？，、：〈〉《》【】“”‘’（）\]\[\x60]+"""
)
_DOMAIN = re.compile(
    r"(?i)(?<![a-z0-9_@.-])(?:[a-z0-9][a-z0-9-]{0,62}\.)+"
    r"(?:com|cn|org|gov|edu|net|int|info|io|co|ai|app|dev|tech|news|xyz|hk|me|ly|tv|site|online|uk|de|jp|fr|au|us|ca|sg|ru|in|cc|tw|it|es|biz|mil|museum|shop|pro|中国|公司|网络)"
    r'(?![a-z0-9_.-])(?::\d+)?(?:[/?#][^\s<>"，。；！？、：）】》]*)?'
)


def strip_links(text):
    text = _REFDEF.sub("", text)
    text = _TAG.sub("", text)
    text = _MARKDOWN.sub(r"\1", text)
    text = re.sub(r"\[([^\]\n]+)\]\[[^\]\n]*\]", r"\1", text)
    text = re.sub(r"(?i)<(?:[a-z]+://|www\.|mailto:)[^>\n]*>", "", text)
    text = re.sub(
        r"(?i)(?:详情见|详见|点击查看|请访问|链接地址|参考网址|网址|链接)[：: ]*(?=https?://|www\.)",
        "",
        text,
    )
    text = _URL.sub("", text)
    text = _DOMAIN.sub("", text)
    text = re.sub(
        r"(?m)^[ \t]*(?:网址|来源|参考链接|链接|详情链接|资料来源)[：:][ \t。]*$",
        "",
        text,
    )
    text = re.sub(r"（[ \t]*）|\([ \t]*\)|<>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def public_answer(reply):
    out = dict(reply)
    for field in ("result", "foreground_summary"):
        out[field] = strip_links(out[field])
    if not out["result"].strip(" 。：，；、"):
        out["result"] = out["foreground_summary"] or "未获得可展示的文字结果，请重试。"
    if not out["foreground_summary"].strip(" 。：，；、"):
        out["foreground_summary"] = "请查看后台返回的文字内容。"
    return out
