"""Which presses in System Settings can change what protects or shares the Mac, and so ask the user first."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Voxt has the same rules (Voxt/internal/sglive/risk_settings.go). Its testdata/risk_settings.json holds both to the
# same answers.
SETTINGS_APP = re.compile(r"System (?:Settings|Preferences)|系统(?:设置|偏好设置)")
# The name of a switch, or the title of a page whose switches all count.
SECURITY = re.compile(
    r"firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)"
    r"|(?:file|screen|media|music|printer|scanner|internet|bluetooth|disc|cd|web|windows) sharing|content caching"
    r"|incoming connections|stealth mode|lockdown|full disk access|guest|administer this computer|reset password|airplay receiver"
    r"|防火墙|文件保险箱|远程(?:登录|管理|桌面|Apple事件|应用程序脚本)|(?:文件|屏幕|媒体|音乐|打印机|扫描仪|互联网|蓝牙|光盘|CD|网站|Windows)共享"
    r"|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问|客人|管理这台电脑|重设密码|隔空播放接收器"
    r"|^(?:sharing|require password|privacy|security|privacy & security|accessibility|input monitoring|automation|app management"
    r"|screen (?:& system audio )?recording|files & folders|developer tools|camera|microphone|location services|local network"
    r"|contacts|calendars|reminders|photos|speech recognition|media & apple music|motion & fitness"
    r"|passkeys access for web browsers|paste from other apps"
    r"|共享|需要密码|隐私|安全性|隐私与安全性|辅助功能|输入监控|自动化|App管理|录屏|录屏与系统录音|文件与文件夹|开发者工具|摄像头|麦克风"
    r"|定位服务|本地网络|通讯录|日历|提醒事项|照片|语音识别|媒体与Apple Music|运动与健身|访问网页浏览器的通行密钥|从其他App粘贴)$",
    re.IGNORECASE,
)
# A button in place of a switch, as FileVault and Lockdown Mode have.
TURNS = re.compile(
    r"^(?:turn (?:on|off)(?:…|\.\.\.| lockdown mode| encryption| filevault| & restart)|(?:open|allow) anyway|allow from anywhere"
    r"|(?:打开|关闭)(?:…|锁定模式|加密|并重新启动)|仍要打开|仍然允许|允许任何来源)$",
    re.IGNORECASE,
)
# Not on a page of something else: in Chinese it is also Open and Close.
BARE_TURNS = re.compile(r"^(?:turn (?:on|off)|allow|打开|关闭|允许)$", re.IGNORECASE)


def changes_security(
    app: str, title: str, role: str, names: Sequence[str], said: str = ""
) -> bool:
    """Judges a press by the app, the title of its window, and the kind and the own names of the control. role is ""
    when nobody could read the control. said is what the model calls it.
    """
    # Note (Jiaxin Deng): the names alone would ask for the row Firewall in the sidebar, which only opens a page.
    if not SETTINGS_APP.fullmatch(app):
        return False
    nameless = not "".join(names).strip()
    page = bool(SECURITY.search(title))

    def is_button(name: str) -> bool:
        bare = (page or not title) and BARE_TURNS.search(name)
        return bool(bare or TURNS.search(name))

    if role == "button":
        return any(map(is_button, names)) or nameless and is_button(said)
    elif role in ("checkbox", "radio"):
        return (
            nameless or not title or page or any(map(SECURITY.search, (*names, said)))
        )
    elif not role:
        return page or any(SECURITY.search(n) or is_button(n) for n in (*names, said))
    else:
        return False
