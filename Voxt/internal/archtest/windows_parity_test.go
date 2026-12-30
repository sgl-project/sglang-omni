package archtest

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestWindowsHelperParity holds testdata/windows-parity-helper.txt to the
// helper protocol: every request of proto.Requests is implemented by
// helper-windows or listed there with what Windows lacks without it. It reads
// helper-windows' source rather than calling it, so that it runs on every
// platform: a request added for the Mac helper fails here, in the Mac and
// Linux CI its author runs, until Windows implements it or the file says what
// Windows misses.
func TestWindowsHelperParity(t *testing.T) {
	implemented := windowsHelperMethods(t)
	listed := windowsParityLedger(t, "../../testdata/windows-parity-helper.txt")
	for _, m := range implemented {
		if !slices.Contains(proto.Requests, m) {
			t.Errorf("helper-windows implements %q, which proto.Requests does not list", m)
		}
	}
	for _, m := range proto.Requests {
		_, missing := listed[m]
		switch has := slices.Contains(implemented, m); {
		case has && missing:
			t.Errorf("helper-windows implements %s: remove it from testdata/windows-parity-helper.txt", m)
		case !has && !missing:
			t.Errorf("helper-windows does not implement %s: implement it in helper-windows (implementedMethods), or add it to testdata/windows-parity-helper.txt with what a Windows user misses without it", m)
		}
	}
	for m := range listed {
		if !slices.Contains(proto.Requests, m) {
			t.Errorf("testdata/windows-parity-helper.txt lists %q, which is not a request of the protocol: remove it", m)
		}
	}
}

// windowsUncheckedFeatures is the number of features
// testdata/windows-features.tsv marks unchecked: nobody has looked yet
// whether they work on Windows as on a Mac.
const windowsUncheckedFeatures = 102

// windowsFeatureStates are the values of windows-features.tsv's windows
// column: same (checked on Windows: as on a Mac), differs, missing,
// windows-only, or unchecked.
var windowsFeatureStates = []string{"same", "differs", "missing", "windows-only", "unchecked"}

// TestWindowsFeatureParity holds testdata/windows-features.tsv to
// testdata/behaviours.tsv: every feature a user has on a Mac says how it
// stands on Windows. A feature added to behaviours.tsv fails here until it is
// listed, and it cannot be listed unchecked: the unchecked ones only shrink,
// with windowsUncheckedFeatures, as someone checks them on Windows. So a Mac
// change that adds a feature says whether Windows has it.
func TestWindowsFeatureParity(t *testing.T) {
	features := map[string]bool{}
	for i, line := range tsvLines(t, "../../testdata/behaviours.tsv", "feature\tlevel\tcheck\tgap") {
		f := strings.Split(line, "\t")
		if len(f) < 1 || f[0] == "" {
			t.Fatalf("behaviours.tsv line %d: no feature", i+2)
		}
		features[f[0]] = true
	}
	listed := map[string]bool{}
	unchecked := 0
	for i, line := range tsvLines(t, "../../testdata/windows-features.tsv", "feature\twindows\tnote") {
		at := fmt.Sprintf("windows-features.tsv line %d", i+2)
		f := strings.Split(line, "\t")
		if len(f) == 2 {
			f = append(f, "") // no note: the lint hooks strip a trailing tab
		}
		if len(f) != 3 {
			t.Errorf("%s: want feature, windows, note: %q", at, line)
			continue
		}
		feature, state, note := f[0], f[1], f[2]
		switch {
		case listed[feature]:
			t.Errorf("%s: %q is listed twice", at, feature)
		case !features[feature]:
			t.Errorf("%s: %q is not a feature of testdata/behaviours.tsv: rename or remove it with the feature", at, feature)
		case !slices.Contains(windowsFeatureStates, state):
			t.Errorf("%s: %q: windows is %q, want one of %v", at, feature, state, windowsFeatureStates)
		case (state == "differs" || state == "missing" || state == "windows-only") && note == "":
			t.Errorf("%s: %q is %s: say how in the note", at, feature, state)
		}
		listed[feature] = true
		if state == "unchecked" {
			unchecked++
		}
	}
	for feature := range features {
		if !listed[feature] {
			t.Errorf("testdata/behaviours.tsv's %q is not in testdata/windows-features.tsv: add it with how it stands on Windows (same, differs, missing or windows-only)", feature)
		}
	}
	if unchecked != windowsUncheckedFeatures {
		t.Errorf("windows-features.tsv has %d unchecked features, want %d: a new feature says how it stands on Windows, and a feature checked on Windows lowers windowsUncheckedFeatures; the unchecked ones only shrink", unchecked, windowsUncheckedFeatures)
	}
}

// tsvLines reads a table's lines after its header, which must be header.
func tsvLines(t *testing.T, path, header string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	if lines[0] != header {
		t.Fatalf("%s: header %q, want %q", path, lines[0], header)
	}
	return lines[1:]
}

// windowsHelperMethods reads the requests helper-windows' implementedMethods
// returns, from its source.
func windowsHelperMethods(t *testing.T) []string {
	t.Helper()
	consts := protoMethodNames(t)
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "../../helper-windows/server_windows.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	var methods []string
	found := false
	ast.Inspect(file, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "implementedMethods" {
			return true
		}
		found = true
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			sel, ok := n.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if pkg, ok := sel.X.(*ast.Ident); ok && pkg.Name == "proto" {
				value, ok := consts[sel.Sel.Name]
				if !ok {
					t.Errorf("implementedMethods: proto.%s is not a method constant", sel.Sel.Name)
				}
				methods = append(methods, value)
			}
			return false
		})
		return false
	})
	if !found || len(methods) == 0 {
		t.Fatal("helper-windows/server_windows.go: no implementedMethods listing proto.Method constants")
	}
	return methods
}

// protoMethodNames maps the names of proto's Method constants to their values.
func protoMethodNames(t *testing.T) map[string]string {
	t.Helper()
	file, err := parser.ParseFile(token.NewFileSet(), "../helper/proto/methods.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]string{}
	for _, decl := range file.Decls {
		gen, ok := decl.(*ast.GenDecl)
		if !ok || gen.Tok != token.CONST {
			continue
		}
		for _, spec := range gen.Specs {
			vs := spec.(*ast.ValueSpec)
			for i, name := range vs.Names {
				if i >= len(vs.Values) {
					continue
				}
				if lit, ok := vs.Values[i].(*ast.BasicLit); ok && lit.Kind == token.STRING && strings.HasPrefix(name.Name, "Method") {
					names[name.Name], _ = strconv.Unquote(lit.Value)
				}
			}
		}
	}
	return names
}

// windowsParityLedger reads a parity file: one entry per line, its key, two
// spaces or more, and what Windows lacks; # starts a comment line.
func windowsParityLedger(t *testing.T, path string) map[string]string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	entries := map[string]string{}
	for i, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, why, ok := strings.Cut(line, "  ")
		why = strings.TrimSpace(why)
		switch {
		case !ok || why == "":
			t.Errorf("%s:%d: %q says nothing of what Windows lacks: write it after two spaces", path, i+1, key)
		case entries[key] != "":
			t.Errorf("%s:%d: %s is listed twice", path, i+1, key)
		}
		entries[key] = why
	}
	return entries
}
