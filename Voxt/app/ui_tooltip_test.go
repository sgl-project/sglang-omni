package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// A shortcut is not part of the name: it follows it, and assistive
// technology reads it apart.
func TestTooltipShortcut(t *testing.T) {
	if got := withKeys("Ask about this", tipKeys("ctrl+right_option")); !strings.HasPrefix(got, "Ask about this"+keyGap) {
		t.Fatalf("%q", got)
	}
	if got := withKeys("Copy", ""); got != "Copy" {
		t.Fatalf("no shortcut: %q", got)
	}
	tt := ui.NewTester(func(c *ui.Context) {
		c.SetTheme(overlayTheme("", true))
		ui.Box(c).Padding(60).Children(func() {
			voiceIconButton(c, "Copy", withKeys("Copy", "C"), icons.Copy, true)
		})
	}, 200, 160)
	frames(tt)
	r, _ := tt.Find("Copy")
	tt.Move(r.X+r.W/2, r.Y+r.H/2)
	frames(tt)
	tt.Advance(time.Second)
	frames(tt)
	if !tt.HasText("Copy" + keyGap + "C") {
		t.Fatalf("texts %q", tt.Texts())
	}
}

// Every tooltip written in the app is one short action: no full stop, no
// bracketed or dotted shortcut. The setup guide's are its own.
func TestTooltipsAreShort(t *testing.T) {
	files, _ := filepath.Glob("app/*.go")
	n := 0
	for _, file := range files {
		if strings.HasSuffix(file, "_test.go") || strings.Contains(filepath.ToSlash(file), "/onboarding") {
			continue
		}
		f, err := parser.ParseFile(token.NewFileSet(), file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(f, func(node ast.Node) bool {
			call, ok := node.(*ast.CallExpr)
			if !ok {
				return true
			}
			var tip ast.Node
			switch fn := call.Fun.(type) {
			case *ast.SelectorExpr:
				if fn.Sel.Name == "Tooltip" && len(call.Args) == 1 {
					tip = call.Args[0]
				}
			case *ast.Ident:
				if fn.Name == "withKeys" || fn.Name == "voiceIconButton" || fn.Name == "cardIconButton" {
					tip = call
				}
			}
			if tip == nil {
				return true
			}
			ast.Inspect(tip, func(node ast.Node) bool {
				if call, ok := node.(*ast.CallExpr); ok {
					if fn, ok := call.Fun.(*ast.Ident); ok && fn.Name == "commandKey" {
						return false // a key
					}
				}
				lit, ok := node.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					return true
				}
				text, _ := strconv.Unquote(lit.Value)
				n++
				if strings.ContainsAny(text, ".·(") || len(strings.Fields(text)) > 5 || strings.Contains(text, "by voice") {
					t.Errorf("%s: %q", file, text)
				}
				return true
			})
			return true
		})
	}
	if n < 40 {
		t.Fatalf("only %d tooltips found", n)
	}
}
