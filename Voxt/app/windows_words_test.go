package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func TestWindowsOpensItsOwnSettings(t *testing.T) {
	for _, pane := range []string{privacyMicrophone, privacyAccessibility, privacySpeech, privacyScreenCapture, privacyAudioCapture, soundInputURL, storageSettingsURL} {
		if got := systemSettingsURLOn("darwin", pane); got != pane {
			t.Errorf("macOS opens %q for %q", got, pane)
		}
		if got := systemSettingsURLOn("windows", pane); !strings.HasPrefix(got, "ms-settings:") {
			t.Errorf("Windows opens %q for %q", got, pane)
		}
	}
}

func TestWindowsAsksForNoSystemAudioPermission(t *testing.T) {
	for _, found := range []string{"", proto.PermDenied, "unknown"} {
		if row := systemAudioPermissionOn("windows", i18n.CurrentTranslator(), found, true); !row.Allowed || row.Ask || row.Open || row.Checking || row.SettingsURL != "" {
			t.Errorf("found %q: %+v", found, row)
		}
	}
}

// macWords are words that name macOS where Windows has its own: they need
// a Windows text (i18n.Platform) on a path Windows shows.
var macWords = regexp.MustCompile(`Keychain|menu bar|\bDock\b|Finder|System Settings|this Mac|Command\+|Globe`)

// macOnlyTexts are the texts with macOS words that Windows never shows, and
// why. A new one needs a Windows text, or a line here.
var macOnlyTexts = map[string]string{
	// Permissions that Windows reports as allowed (permission.windowsSys),
	// so the rows that ask or open the settings never show there.
	"Adds Voxt to the list in System Settings": "asks only while not allowed",
	"Asked: check System Settings":             "system audio needs no permission on Windows",
	"If you allowed it when macOS asked, it is on. No prompt means macOS asked before. Check it in System Settings.":                           "system audio needs no permission on Windows",
	"macOS cannot recognise your main language on this Mac. Add it in System Settings → Keyboard → Dictation, or choose another speech model.": "macOS dictation",
	"Finder search": "macOS's branch of systemShortcutNameOn",
	// fn and the Globe key: Windows never sees fn, so its presets do not
	// work there (a separate problem).
	"fn: matches Auralink and many Voxt 1.x setups. Watch for clashes with the Globe key and input sources.":                "fn preset",
	"macOS may react to fn too (the Globe key). If it gets in the way, set it to Do Nothing in System Settings → Keyboard.": "fn preset",
	"%s: one-handed and Voxt's default. Good when fn is the Globe key or shared with Auralink.":                             "fn and Auralink are Mac-only",
	// The Apple-silicon Desktop installer and its helper UI.
	"In System Settings, enable DSH Computer Use. Background Chrome does not need these permissions.": "Vocode",
}

// TestWindowsTextsHaveWindowsWords: every user-visible text with a macOS
// word has a Windows text or is on a path Windows never shows (#6048: the
// Keychain, the menu bar, "this Mac" and Command+Return on Windows).
func TestWindowsTextsHaveWindowsWords(t *testing.T) {
	files, _ := filepath.Glob("app/*.go")
	more, _ := filepath.Glob("internal/uitext/*.go")
	used := map[string]bool{}
	for _, name := range append(files, more...) {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, name, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if recv, ok := sel.X.(*ast.Ident); !ok || recv.Name != "i18n" && recv.Name != "translator" {
				return true
			}
			var msgs []ast.Expr
			switch sel.Sel.Name {
			case "T":
				msgs = call.Args[:min(1, len(call.Args))]
			case "X":
				msgs = call.Args[min(1, len(call.Args)):min(2, len(call.Args))]
			case "N":
				msgs = call.Args[min(1, len(call.Args)):min(3, len(call.Args))]
			}
			for _, arg := range msgs {
				lit, ok := arg.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					continue
				}
				msg, _ := strconv.Unquote(lit.Value)
				if !macWords.MatchString(msg) {
					continue
				}
				if _, ok := macOnlyTexts[msg]; ok {
					used[msg] = true
					continue
				}
				t.Errorf("%s: %q names macOS: give it a Windows text with i18n.Platform, or list it in macOnlyTexts with the reason Windows never shows it", fset.Position(lit.Pos()), msg)
			}
			return true
		})
	}
	for msg := range macOnlyTexts {
		if !used[msg] {
			t.Errorf("macOnlyTexts lists %q, which no code uses any more", msg)
		}
	}
}
