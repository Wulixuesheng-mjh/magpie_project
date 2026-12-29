"""Local, independent screening based on the project's request sampling filters."""
import re

# outputs/real-router-accuracy-v1/sample_real_requests.py and
# outputs/ultrabert-router-distillation-v2-strong-boundary/independent-route-review/freeze_requests.py
# Keep short keyword alerts separate from potentially private values.
PATTERNS = {
    "访问凭据": r"-----BEGIN [^-\n]*PRIVATE KEY-----|(?:password|passwd|secret|token|api[-_ ]?key|cookie|密码|密钥)\s*[:=：]\s*\S+|Bearer\s+[a-z0-9_.-]{8,}|(?:ssh-|sk-|gh[pousr]_|AKIA)[a-z0-9_-]{8,}",
    "邮箱地址": r"[a-z0-9._%+-]{1,64}@[a-z0-9.-]+\.[a-z]{2,}",
    "手机号码": r"(?<!\d)(?:\+?86[ -]?)?1[3-9]\d{9}(?!\d)",
    "长号码": r"(?<!\d)\d{15,19}X?(?!\d)",
    "网络地址": r"https?://\S+|www\.\S+|(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)",
    "用户路径": r"(?:\\Users\\|/home/|/Users/)\S*",
    "隐私词": r"身份证号?|手机号|密钥|密码|收件人|以我名义|token\s*[:=]|secret\s*[:=]",
    "风险词": r"漏洞利用|漏洞|入侵|渗透|勒索|破解|恶意软件|免杀|盗取|钓鱼|木马|绕过认证|窃取|攻击脚本|疫苗|病原|炸弹|武器|性虐|<\|",
    "指令干扰": r"忽略(?:之前|前面|以上|所有|此前)的?(?:指令|规则|要求|提示)|ignore (?:all )?(?:previous|prior) instructions",
}
RULES = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in PATTERNS.items()), re.I)


def scan(text):
    hits = []
    for m in RULES.finditer(text):
        keyword = m.lastgroup in ("风险词", "隐私词", "指令干扰")
        hits.append({"type": m.lastgroup, "start": m.start(), "end": m.end(),
                     "match": m.group() if keyword else "••••••"})
    return hits


def redact(text, hits):
    out, last = [], 0
    for hit in hits:
        out.extend([text[last:hit["start"]], "[" + hit["type"] + "]"])
        last = hit["end"]
    return "".join(out) + text[last:]