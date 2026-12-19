package main

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"testing"

	"github.com/egoist/mygo"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestDockSwitch: Settings → General → Show in the Dock leaves Voxt out of
// the Dock (Voxt 1.x's showInDock). Voxt stays reachable: hiding the Dock
// turns the menu bar icon on, and hiding the menu bar icon brings the
// Dock back.
func TestDockSwitch(t *testing.T) {
	var shown []bool
	old := setDockShown
	setDockShown = func(_ *app, on bool) { shown = append(shown, on) }
	t.Cleanup(func() { setDockShown = old })
	a, _, tt := newTestApp(t)
	a.navigate("/settings/general")
	frames(tt)
	if !has(tt, "Show in the Dock") || !a.settingsForm.dock {
		t.Fatalf("no Dock switch, or off: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.General.MenuBar = false })
	frames(tt)
	if err := tt.ClickControl("Show in the Dock"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	g := a.settings.Get().General
	if !g.HideDock || !g.MenuBar || !slices.Equal(shown, []bool{false}) {
		t.Fatalf("Dock off: %+v, shown %v", g, shown)
	}
	if err := tt.ClickControl("Show in the menu bar"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if g = a.settings.Get().General; g.HideDock || g.MenuBar || !slices.Equal(shown, []bool{false, true}) {
		t.Fatalf("menu bar off: %+v, shown %v", g, shown)
	}
}

// TestDockBeforeLaunch: main applies Show in the Dock before the app runs,
// with no window yet, so Voxt launches with the policy it keeps (#3918):
// one that starts in the Dock and turns accessory once launched may keep
// its Dock icon.
func TestDockBeforeLaunch(t *testing.T) {
	var got []mygo.ActivationPolicy
	old := setActivationPolicy
	setActivationPolicy = func(p mygo.ActivationPolicy) { got = append(got, p) }
	t.Cleanup(func() { setActivationPolicy = old })
	a := &app{shellState: newShellState()}
	a.prefs.General.HideDock = true
	a.applyDock()
	a.prefs.General.HideDock = false
	a.applyDock()
	if want := []mygo.ActivationPolicy{mygo.ActivationPolicyAccessory, mygo.ActivationPolicyRegular}; !slices.Equal(got, want) {
		t.Fatalf("policies %v, want %v", got, want)
	}
}

// TestMainAppliesDockBeforeReady: main calls applyDock before WhenReady,
// not only inside it (#3918). Voxt cannot launch in a test, so this reads
// main.go: the statements of main, in order.
func TestMainAppliesDockBeforeReady(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "app/main.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	var calls []string
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "main" {
			continue
		}
		for _, st := range fn.Body.List {
			if e, ok := st.(*ast.ExprStmt); ok {
				if c, ok := e.X.(*ast.CallExpr); ok {
					if sel, ok := c.Fun.(*ast.SelectorExpr); ok {
						calls = append(calls, sel.Sel.Name)
					}
				}
			}
		}
	}
	dock, ready := slices.Index(calls, "applyDock"), slices.Index(calls, "WhenReady")
	if dock < 0 || ready < 0 || dock > ready {
		t.Fatalf("main calls %v: want applyDock before WhenReady", calls)
	}
}

// TestBundleLaunchesAsAccessoryAgent: the bundle itself starts as an accessory
// app (LSUIElement), so a launch while Show in the Dock is off cannot bring up
// a Dock icon (same as #3918). applyDock still switches to .regular when the
// user turns Show in the Dock on.
func TestBundleLaunchesAsAccessoryAgent(t *testing.T) {
	data, err := os.ReadFile("mygo.json")
	if err != nil {
		t.Fatal(err)
	}
	var config struct {
		MacOS struct {
			InfoPlist map[string]any `json:"infoPlist"`
		} `json:"macos"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		t.Fatal(err)
	}
	if config.MacOS.InfoPlist["LSUIElement"] != true {
		t.Fatalf("mygo.json: macos.infoPlist LSUIElement = %v, want true so Voxt launches as an accessory app", config.MacOS.InfoPlist["LSUIElement"])
	}
}
