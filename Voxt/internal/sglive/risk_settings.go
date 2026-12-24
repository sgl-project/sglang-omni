package sglive

import (
	"regexp"
	"slices"
	"strings"
)

// The rules for the switches of System Settings are the gateway's (examples/sglive/gateway/executor/settings_risk.py).
// testdata/risk_settings.json holds both to the same answers.
var (
	settingsApp = regexp.MustCompile(`^(?:System (?:Settings|Preferences)|系统(?:设置|偏好设置))$`)

	// security is the name of a switch, or the title of a page whose switches all count.
	security = regexp.MustCompile(`(?i)firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)` +
		`|(?:file|screen|media|music|printer|scanner|internet|bluetooth|disc|cd|web|windows) sharing|content caching` +
		`|incoming connections|stealth mode|lockdown|full disk access|guest|administer this computer|reset password|airplay receiver` +
		`|防火墙|文件保险箱|远程(?:登录|管理|桌面|Apple事件|应用程序脚本)|(?:文件|屏幕|媒体|音乐|打印机|扫描仪|互联网|蓝牙|光盘|CD|网站|Windows)共享` +
		`|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问|客人|管理这台电脑|重设密码|隔空播放接收器` +
		`|^(?:sharing|require password|privacy|security|privacy & security|accessibility|input monitoring|automation|app management` +
		`|screen (?:& system audio )?recording|files & folders|developer tools|camera|microphone|location services|local network` +
		`|contacts|calendars|reminders|photos|speech recognition|media & apple music|motion & fitness` +
		`|passkeys access for web browsers|paste from other apps` +
		`|共享|需要密码|隐私|安全性|隐私与安全性|辅助功能|输入监控|自动化|App管理|录屏|录屏与系统录音|文件与文件夹|开发者工具|摄像头|麦克风` +
		`|定位服务|本地网络|通讯录|日历|提醒事项|照片|语音识别|媒体与Apple Music|运动与健身|访问网页浏览器的通行密钥|从其他App粘贴)$`)

	// turns is the name of a button in place of a switch, as FileVault and Lockdown Mode have.
	turns = regexp.MustCompile(`(?i)^(?:turn (?:on|off)(?:…|\.\.\.| lockdown mode| encryption| filevault| & restart)|(?:open|allow) anyway|allow from anywhere` +
		`|(?:打开|关闭)(?:…|锁定模式|加密|并重新启动)|仍要打开|仍然允许|允许任何来源)$`)

	// bareTurns does not count on a page of something else: in Chinese it is also Open and Close.
	bareTurns = regexp.MustCompile(`(?i)^(?:turn (?:on|off)|allow|打开|关闭|允许)$`)
)

// changesSecurity reports whether a press of a control of role, in the window title of app, can change what protects or
// shares the Mac. names are the control's own, and said is what the model calls it.
//
// Note (Jiaxin Deng): the names alone would ask for the row Firewall in the sidebar, which only opens a page.
func changesSecurity(app, title, role string, names []string, said string) bool {
	if !settingsApp.MatchString(app) {
		return false
	}
	nameless := strings.TrimSpace(strings.Join(names, "")) == ""
	all := append(slices.Clone(names), said)
	page := security.MatchString(title)
	button := func(name string) bool {
		return turns.MatchString(name) || (page || title == "") && bareTurns.MatchString(name)
	}
	switch role {
	case "button":
		return slices.ContainsFunc(names, button) || nameless && button(said)
	case "checkbox", "radio":
		return nameless || title == "" || page || slices.ContainsFunc(all, security.MatchString)
	case "": // nobody could read it
		return page || slices.ContainsFunc(all, security.MatchString) || slices.ContainsFunc(all, button)
	}
	return false
}

// changesSecurity judges a click that was planned on the look. An older look has no target any more.
func (l Look) changesSecurity(act Act, labels []string) bool {
	if l.View != act.View || act.Control < 1 || act.Control > len(l.Controls) {
		return false
	}
	return changesSecurity(l.App, l.Title, l.Controls[act.Control-1].Role, labels, act.Element)
}
