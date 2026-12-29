package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"regexp"
	"runtime"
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
	if runtime.GOOS != "windows" {
		t.Skip("Windows only")
	}
	for _, found := range []string{"", proto.PermDenied, "unknown"} {
		if row := systemAudioPermission(i18n.CurrentTranslator(), found, false); !row.Allowed || row.Ask || row.Open {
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
	"Voxt does not have microphone access. Allow it in System Settings.": "microphone always allowed",
	"Adds Voxt to the list in System Settings":                           "asks only while not allowed",
	"Open System Settings":                                               "opens only while not allowed",
	"Asked: check System Settings":                                       "system audio needs no permission on Windows",
	"If you allowed it when macOS asked, it is on. No prompt means macOS asked before. Check it in System Settings.":                           "system audio needs no permission on Windows",
	"macOS cannot recognise your main language on this Mac. Add it in System Settings → Keyboard → Dictation, or choose another speech model.": "macOS dictation",
	"The languages of macOS dictation that this Mac recognises on device (System Settings → Keyboard → Dictation)":                             "macOS dictation",
	"Finder search": "macOS's branch of systemShortcutNameOn",
	// fn and the Globe key: Windows never sees fn, so its presets do not
	// work there (a separate problem).
	"To keep fn, set the Globe key to Do Nothing in System Settings → Keyboard.":                                            "Windows does not report fn",
	"On macOS, fn (Globe) may switch input sources":                                                                         "Windows does not report fn",
	"fn: matches Auralink and many Voxt 1.x setups. Watch for clashes with the Globe key and input sources.":                "fn preset",
	"macOS may react to fn too (the Globe key). If it gets in the way, set it to Do Nothing in System Settings → Keyboard.": "fn preset",
	"%s: one-handed and Voxt's default. Good when fn is the Globe key or shared with Auralink.":                             "fn and Auralink are Mac-only",
	// Speaker recognition by voice: the voiceprint encoder is not built for
	// Windows (docs/windows-packaging.md).
	"For each eligible MOSS final pass, including re-transcription, Voxt compares remote voices on this Mac. Voiceprints may be regulated biometric data. Check local law and obtain any required consent before each meeting. Voxt does not upload or save voiceprints or compare people across meetings. Speaker numbers are saved with the transcript and may be wrong. Turning this off does not undo saved labels.": "voiceprints",
	"Voxt will compare remote voices on this Mac. You can review the suggestions before saving. The recording, transcript text, translations and existing labels stay unchanged.":                                                                                                                                                                                                                                        "voiceprints",
	// Speakers as they speak: a Core ML model, which Windows cannot run (a
	// separate problem: the option is still offered there).
	"199 MB, on this Mac. Up to eight voices": "Core ML speaker model",
	// Vocode and SGLive: not offered on Windows (tasksRunHere, sgliveShipped).
	"In System Settings, enable DSH Computer Use. Background Chrome does not need these permissions.": "Vocode",
	"DeepSeek Harness does not run on this Mac.":                                                      "Vocode",
	"DeepSeek Harness is not on this Mac yet.":                                                        "Vocode",
	"How much free disk space does this Mac have?":                                                    "Vocode",
	"Speak a task, and Voxt works on it in a folder on this Mac":                                      "Vocode",
	"Let the task operate apps on this Mac?":                                                          "Vocode",
	"If “Remember sign-ins” is on, Voxt saves the sign-in on this Mac.":                               "Vocode",
	"Check in System Settings":                                                                        "SGLive",
	"This data goes to a server on this Mac.":                                                         "SGLive",
	"Control this Mac with your voice":                                                                "SGLive",
	"No LLM service is ready that SGLive can use. Add one with an API key and an https address, or a server on this Mac. ChatGPT sign-in does not work here.":                                                          "SGLive",
	"SGLive did not start, because Voxt does not have the permission “%s”. Allow Voxt in System Settings → Privacy & Security, then try again. If that does not help, quit and reopen Voxt.":                           "SGLive",
	"SGLive needs the permission “%s”. Allow Voxt in System Settings → Privacy & Security, and SGLive goes on by itself.":                                                                                              "SGLive",
	"SGLive did not start, because Voxt may not record the screen. Allow Voxt in System Settings → Privacy & Security → Screen & System Audio Recording, then try again. If that does not help, quit and reopen Voxt.": "SGLive",
	"Keep the sign-ins you make in the task browser in separate Chrome profiles on this Mac, one for each site. Each task still asks for access. Turning this off stops reuse without deleting saved data.":            "Vocode",
	"SGLive did not start, because Voxt could not read the model's key from the Keychain.":                                                                                                                             "SGLive",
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
