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
	security = regexp.MustCompile(`(?i)firewall|filevault|remote (?:login|management|desktop|apple ?events|application scripting)|sharing|content caching` +
		`|incoming connections|stealth mode|lockdown|full disk access|防火墙|文件保险箱|远程|共享|内容缓存|传入连接|隐身模式|锁定模式|完全磁盘访问|磁盘进行完全访问` +
		`|^(?:privacy|security|privacy & security|accessibility|input monitoring|screen (?:& system audio )?recording|automation|app management` +
		`|files & folders|developer tools|camera|microphone|location services|local network` +
		`|隐私|安全性|隐私与安全性|辅助功能|输入监控|录屏|录屏与系统录音|自动化|App管理|文件与文件夹|开发者工具|摄像头|麦克风|定位服务|本地网络)$`)

	// turns is the name of a button in place of a switch, as FileVault and Lockdown Mode have.
	turns = regexp.MustCompile(`(?i)^(?:turn (?:on|off)(?:[^a-z].*)?|(?:打开|关闭)(?:…|锁定模式|加密|并重新启动)?)$`)
)

// changesSecurity reports whether a press of a control of role, in the window title of app, can change what protects or
// shares the Mac. names are the control's and what the model calls it.
//
// Note (Jiaxin Deng): the names alone would ask for the row Firewall in the sidebar, which only opens a page.
func changesSecurity(app, title, role string, names ...string) bool {
	if !settingsApp.MatchString(app) {
		return false
	}
	switch role {
	case "button":
		return slices.ContainsFunc(names, turns.MatchString)
	case "checkbox", "radio":
		unnamed := strings.TrimSpace(strings.Join(names, "")) == ""
		return unnamed || security.MatchString(title) || slices.ContainsFunc(names, security.MatchString)
	case "": // nobody could read it
		return slices.ContainsFunc(names, security.MatchString)
	}
	return false
}

// changesSecurity judges a click that was planned on the look. An older look has no target any more.
func (l Look) changesSecurity(act Act, labels []string) bool {
	if l.View != act.View || act.Control < 1 || act.Control > len(l.Controls) {
		return false
	}
	return changesSecurity(l.App, l.Title, l.Controls[act.Control-1].Role, append(slices.Clone(labels), act.Element)...)
}
