package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestWindowsWebsiteRulesKnowBrowsers: the Windows helper names an app by a
// hash of its path (win32.…), so website rules knew no browser there until
// the user added one by hand. Chrome and Edge are now known by their
// program's name: the session reads their tab's address, and Settings ›
// App rules › Browsers lists the installed ones with their icons and the
// others by name, without Safari.
func TestWindowsWebsiteRulesKnowBrowsers(t *testing.T) {
	a, _, _ := newTestApp(t)
	appctx.Builtin = appctx.BuiltinOn("windows") // newTestApp's cleanup puts the Mac's back
	chrome := proto.App{PID: 41, BundleID: "win32.0f3ac1", Name: "chrome"}
	slack := proto.App{PID: 42, BundleID: "win32.9d9d00", Name: "slack"}
	isBrowser := a.sceneConfig().IsBrowser
	if !isBrowser(appctx.BrowserKey(chrome.BundleID, chrome.Name, "")) || isBrowser(appctx.BrowserKey(slack.BundleID, slack.Name, "")) {
		t.Error("Chrome is not a browser on Windows, or Slack is")
	}

	const chromePath = `C:\Program Files\Google\Chrome\Application\chrome.exe`
	dialog := buildAppEnhancementBrowsersDialog(i18n.CurrentTranslator(), appEnhancementViewStateInput{Apps: []proto.AppInfo{
		{BundleID: "win32.0f3ac1", Name: "chrome", Path: chromePath},
		{BundleID: "win32.9d9d00", Name: "slack", Path: `C:\Users\u\AppData\Local\slack\slack.exe`},
	}})
	var names []string
	for _, row := range dialog.Rows {
		names = append(names, row.Ref.Name)
		if row.Ref.Name == "Google Chrome" && row.Ref.Path != chromePath {
			t.Errorf("Chrome's row has no icon path: %+v", row.Ref)
		}
	}
	if len(names) != 1 || names[0] != "Google Chrome" {
		t.Errorf("installed browsers %v, want Google Chrome", names)
	}
	if !strings.Contains(dialog.OthersText, "Microsoft Edge") || strings.Contains(dialog.OthersText, "Safari") {
		t.Errorf("others: %q, want Edge and no Safari", dialog.OthersText)
	}
}
