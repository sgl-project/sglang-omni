package sglive

import (
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// The rules for the switches of System Settings are the gateway's (examples/sglive/gateway/executor/settings_risk.py).
// testdata/risk_settings.json holds both to the same answers.
var (
	// settingsApp is the app's name in every language of macOS.
	settingsApp = regexp.MustCompile(`^(?:System (?:Settings|Preferences)|系统(?:设置|偏好设置)|系統設定|システム設定|시스템 설정|Ajustes (?:del|do) Sistema` +
		`|Cài đặt hệ thống|Configuraci(?:ó|ón) del Sistema|Configurări sistem|Definições do Sistema` +
		`|Impostazioni di Sistema|Järjestelmä\x{ad}?asetukset|Nastavení systému|Nastavitve sistema` +
		`|Pengaturan Sistem|Postavke sustava|Rendszerbeállítások|Réglages [Ss]ystème|Seting Sistem` +
		`|Sistem Ayarları|System\x{ad}?einstellungen|System\x{ad}?innstillinger|Systeeminstellingen` +
		`|Systemindstillinger|Systeminställningar|Systémové nastavenia|Ustawienia systemowe` +
		`|Ρυθμίσεις συστήματος|Системні параметри|Системные настройки|הגדרות המערכת|إعدادات النظام` +
		`|सिस्टम सेटिंग|การตั้งค่าระบบ)$`)

	// security is the name of a switch, or the title of a page whose button Turn On counts.
	security = regexp.MustCompile(`(?i)firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)` +
		`|(?:file|screen|media|music|printer|scanner|internet|bluetooth|disc|cd|web|windows) sharing|content caching` +
		`|incoming connections|stealth mode|lockdown|full disk access|guest|administer this computer|reset password|airplay receiver|dictation|on-device mode|nearby mac or ipad` +
		`|防火墙|文件保险箱|远程(?:登录|管理|桌面|Apple事件|应用程序脚本)|(?:文件|屏幕|媒体|音乐|打印机|扫描仪|互联网|蓝牙|光盘|CD|网站|Windows)共享` +
		`|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问|客人|管理这台电脑|重设密码|隔空播放接收器|听写|设备端模式|附近的Mac或iPad` +
		`|^(?:sharing|require password|privacy|security|privacy & security|accessibility|input monitoring|automation|app management|device control and data access` +
		`|screen (?:& system audio )?recording|files & folders|developer tools|camera|microphone|location services|local network` +
		`|contacts|calendars|reminders|photos|speech recognition|media & apple music|motion & fitness` +
		`|passkeys access for web browsers|paste from other apps` +
		`|共享|需要密码|隐私|安全性|隐私与安全性|辅助功能|输入监控|自动化|App管理|录屏|录屏与系统录音|文件与文件夹|开发者工具|摄像头|麦克风` +
		`|定位服务|本地网络|通讯录|联系人|设备控制和数据访问|日历|提醒事项|照片|语音识别|媒体与Apple Music|运动与健身|访问网页浏览器的通行密钥|从其他App粘贴)$`)

	// harmlessPage has no switch that protects or shares the Mac, but for one that security names. A laptop's page Battery has its
	// charge in the title.
	harmlessPage = regexp.MustCompile(`(?i)^(?:appearance|displays|desktop & dock|wallpaper|screen saver|sound|keyboard|trackpad|mouse|game controllers|notifications` +
		`|menu bar|control center|battery(?: – .*)?|date & time|language & region` +
		`|外观|显示器|桌面与程序坞|墙纸|屏幕保护程序|声音|键盘|触控板|鼠标|游戏控制器|通知|菜单栏|控制中心|电池(?: – .*)?|日期与时间|语言与地区)$`)
	// harmlessSwitch asks on no page but one of security.
	harmlessSwitch = regexp.MustCompile(`(?i)^(?:wi[-‑]fi|bluetooth|蓝牙|allow notifications|允许通知)$`)

	// turns is the name of a button in place of a switch, as FileVault has, or of one that lets somebody in.
	turns = regexp.MustCompile(`(?i)^(?:turn off|turn on(?:…|\.\.\.| lockdown mode| encryption| filevault| & restart)$|allow(?:[^a-z]|$)|open anyway|enable users?(?:…|\.\.\.))` +
		`|^(?:关闭.|打开(?:…|锁定模式|加密|并重新启动|并重启)$|允许|仍然允许|仍要打开|启用用户)`)

	// bareTurns does not count on a page of something else: in Chinese it is also Open and Close.
	bareTurns = regexp.MustCompile(`(?i)^(?:turn on|打开|关闭)$`)
)

// changesSecurity reports whether a press of a control of role, in the window title of app, can change what protects or
// shares the Mac. names are the control's own, and said is what the model calls it. role is "" when nobody could read
// what is pressed, and "group" when it is known to be no control.
//
// Note (Jiaxin Deng): a switch asks unless it is known to be harmless, because macOS renames its pages. A button or a
// row does not: most of them only open a page.
func changesSecurity(app, title, role string, names []string, said string) bool {
	if !settingsApp.MatchString(app) {
		return false
	}
	blank := func(name string) bool { return strings.TrimSpace(name) == "" }
	names = slices.DeleteFunc(slices.Clone(names), blank)
	all := slices.DeleteFunc(append(slices.Clone(names), said), blank)
	page := security.MatchString(title)
	button := func(name string) bool {
		return turns.MatchString(name) || (page || title == "") && bareTurns.MatchString(name)
	}
	switch role {
	case "button":
		return slices.ContainsFunc(names, button) || len(names) == 0 && button(said)
	case "group":
		return page || slices.ContainsFunc(all, security.MatchString) || slices.ContainsFunc(all, button)
	case "checkbox", "radio", "":
		if page || slices.ContainsFunc(all, security.MatchString) || role == "" && slices.ContainsFunc(all, button) {
			return true
		}
		if role == "" {
			names = all
		} else if len(names) == 0 {
			return true
		}
		other := func(name string) bool { return !harmlessSwitch.MatchString(name) }
		return !harmlessPage.MatchString(title) && (len(names) == 0 || slices.ContainsFunc(names, other))
	}
	return false
}

// changesSecurity judges an act that was planned on the look. An older look has no target any more.
func (l Look) changesSecurity(act Act, target proto.ScreenTargetResult) bool {
	if act.View == "" || l.View != act.View {
		return false
	}
	role := "" // nobody says what kind of control has the focus
	switch act.Action {
	case proto.ScreenClick:
		if act.Control < 1 || act.Control > len(l.Controls) {
			return false
		}
		role = l.Controls[act.Control-1].Role
	case proto.ScreenKey:
		if !pressesFocus(act.Key) {
			return false
		}
		if target.Editable {
			role = "button" // Return in a text field presses only the default button
		}
	default:
		return false
	}
	return changesSecurity(l.App, l.Title, role, target.Labels, act.Element)
}

// settingText is label for the card, with the page if that says what the switch is for.
func (l Look) settingText(label string) string {
	if l.Title == "" || security.MatchString(label) {
		return shortLabel(label)
	}
	return shortLabel(label) + " (" + shortLabel(l.Title) + ")"
}
