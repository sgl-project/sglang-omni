"""Which presses in System Settings can change what protects or shares the Mac, and so ask the user first."""

from __future__ import annotations

import re

# Voxt has the same rules (Voxt/internal/sglive/risk_settings.go). Its testdata/risk_settings.json holds both to the
# same answers.
SETTINGS_APP = re.compile(r"System (?:Settings|Preferences)|系统(?:设置|偏好设置)")
# The name of a switch, or the title of a page whose switches all count.
SECURITY = re.compile(
    r"firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)|sharing|content caching"
    r"|incoming connections|stealth mode|lockdown|full disk access|防火墙|文件保险箱|远程|共享|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问"
    r"|^(?:privacy|security|privacy & security|accessibility|input monitoring|screen (?:& system audio )?recording|automation|app management"
    r"|files & folders|developer tools|camera|microphone|location services|local network"
    r"|隐私|安全性|隐私与安全性|辅助功能|输入监控|录屏|录屏与系统录音|自动化|App管理|文件与文件夹|开发者工具|摄像头|麦克风|定位服务|本地网络)$",
    re.IGNORECASE,
)
# A button in place of a switch, as FileVault and Lockdown Mode have.
TURNS = re.compile(
    r"^(?:turn (?:on|off)(?:[^a-z].*)?|(?:打开|关闭)(?:…|锁定模式|加密|并重新启动)?)$",
    re.IGNORECASE,
)


def changes_security(app: str, title: str, role: str, *names: str) -> bool:
    """Judges a press by the app, the title of its window, and the kind and the names of the control. role is "" when
    nobody could read the control; the only name is then what the model calls it.
    """
    # Note (Jiaxin Deng): the names alone would ask for the row Firewall in the sidebar, which only opens a page.
    if not SETTINGS_APP.fullmatch(app):
        return False
    elif role == "button":
        return any(map(TURNS.search, names))
    elif role in ("checkbox", "radio"):
        unnamed = not "".join(names).strip()
        return unnamed or any(map(SECURITY.search, (title, *names)))
    elif not role:
        return any(map(SECURITY.search, names))
    else:
        return False
