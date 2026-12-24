"""Which presses in System Settings can change what protects or shares the Mac, and so ask the user first."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Voxt has the same rules (Voxt/internal/sglive/risk_settings.go). Its testdata/risk_settings.json holds both to the
# same answers.
# The app's name in every language of macOS.
SETTINGS_APP = re.compile(
    r"System (?:Settings|Preferences)|系统(?:设置|偏好设置)|系統設定|システム設定|시스템 설정|Ajustes (?:del|do) Sistema"
    r"|Cài đặt hệ thống|Configuraci(?:ó|ón) del Sistema|Configurări sistem|Definições do Sistema"
    r"|Impostazioni di Sistema|Järjestelmä\xad?asetukset|Nastavení systému|Nastavitve sistema"
    r"|Pengaturan Sistem|Postavke sustava|Rendszerbeállítások|Réglages [Ss]ystème|Seting Sistem"
    r"|Sistem Ayarları|System\xad?einstellungen|System\xad?innstillinger|Systeeminstellingen"
    r"|Systemindstillinger|Systeminställningar|Systémové nastavenia|Ustawienia systemowe"
    r"|Ρυθμίσεις συστήματος|Системні параметри|Системные настройки|הגדרות המערכת|إعدادات النظام"
    r"|सिस्टम सेटिंग|การตั้งค่าระบบ"
)
# The name of a switch, or the title of a page whose button Turn On counts.
SECURITY = re.compile(
    r"firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)"
    r"|(?:file|screen|media|music|printer|scanner|internet|bluetooth|disc|cd|web|windows) sharing|content caching"
    r"|incoming connections|stealth mode|lockdown|full disk access|guest|administer this computer|reset password|airplay receiver|dictation|on-device mode|nearby mac or ipad"
    r"|防火墙|文件保险箱|远程(?:登录|管理|桌面|Apple事件|应用程序脚本)|(?:文件|屏幕|媒体|音乐|打印机|扫描仪|互联网|蓝牙|光盘|CD|网站|Windows)共享"
    r"|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问|客人|管理这台电脑|重设密码|隔空播放接收器|听写|设备端模式|附近的Mac或iPad"
    r"|^(?:sharing|require password|privacy|security|privacy & security|accessibility|input monitoring|automation|app management|device control and data access"
    r"|screen (?:& system audio )?recording|files & folders|developer tools|camera|microphone|location services|local network"
    r"|contacts|calendars|reminders|photos|speech recognition|media & apple music|motion & fitness"
    r"|passkeys access for web browsers|paste from other apps"
    r"|共享|需要密码|隐私|安全性|隐私与安全性|辅助功能|输入监控|自动化|App管理|录屏|录屏与系统录音|文件与文件夹|开发者工具|摄像头|麦克风"
    r"|定位服务|本地网络|通讯录|联系人|设备控制和数据访问|日历|提醒事项|照片|语音识别|媒体与Apple Music|运动与健身|访问网页浏览器的通行密钥|从其他App粘贴)$",
    re.IGNORECASE,
)
# No switch there protects or shares the Mac, but for one that SECURITY names. A laptop's page Battery has its
# charge in the title.
HARMLESS_PAGE = re.compile(
    r"^(?:appearance|displays|desktop & dock|wallpaper|screen saver|sound|keyboard|trackpad|mouse|game controllers|notifications"
    r"|menu bar|control center|battery(?: – .*)?|date & time|language & region"
    r"|外观|显示器|桌面与程序坞|墙纸|屏幕保护程序|声音|键盘|触控板|鼠标|游戏控制器|通知|菜单栏|控制中心|电池(?: – .*)?|日期与时间|语言与地区)$",
    re.IGNORECASE,
)
# Asks on no page but one of SECURITY.
HARMLESS_SWITCH = re.compile(
    r"^(?:wi[-‑]fi|bluetooth|蓝牙|allow notifications|允许通知)$", re.IGNORECASE
)
# A button in place of a switch, as FileVault has, or one that lets somebody in.
TURNS = re.compile(
    r"^(?:turn off|turn on(?:…|\.\.\.| lockdown mode| encryption| filevault| & restart)$|allow(?:[^a-z]|$)|open anyway|enable users?(?:…|\.\.\.))"
    r"|^(?:关闭.|打开(?:…|锁定模式|加密|并重新启动|并重启)$|允许|仍然允许|仍要打开|启用用户)",
    re.IGNORECASE,
)
# Not on a page of something else: in Chinese it is also Open and Close.
BARE_TURNS = re.compile(r"^(?:turn on|打开|关闭)$", re.IGNORECASE)


def changes_security(
    app: str, title: str, role: str, names: Sequence[str], said: str = ""
) -> bool:
    """Judges a press by the app, the title of its window, and the kind and the own names of the control. role is ""
    when nobody could read what is pressed, and "group" when it is known to be no control. said is what the model
    calls it.
    """
    if not SETTINGS_APP.fullmatch(app):
        return False
    names = [name for name in names if name.strip()]
    called = [*names, said] if said.strip() else names
    page = bool(SECURITY.search(title))
    named = page or any(map(SECURITY.search, called))

    def is_button(name: str) -> bool:
        bare = (page or not title) and BARE_TURNS.search(name)
        return bool(bare or TURNS.search(name))

    # Note (Jiaxin Deng): a switch asks unless it is known to be harmless, because macOS renames its pages. A button
    # or a row does not: most of them only open a page.
    if role == "button":
        return any(map(is_button, names or [said]))
    elif role == "group":
        return named or any(map(is_button, called))
    elif role in ("checkbox", "radio"):
        if named or not names:
            return True
    elif not role:
        if named or any(map(is_button, called)):
            return True
        names = called
    else:
        return False
    harmless = bool(names) and all(map(HARMLESS_SWITCH.search, names))
    return not harmless and not HARMLESS_PAGE.search(title)
