package archtest

import (
	"go/ast"
	"testing"
)

// TestUnifiedModelPageRequirement keeps Settings → Models and Settings → AI
// services on one card renderer and one serialized settings state.
func TestUnifiedModelPageRequirement(t *testing.T) {
	files := parseRootFiles(t)
	var section *ast.FuncDecl
	for _, file := range files {
		for _, declaration := range file.syntax.Decls {
			if function, ok := declaration.(*ast.FuncDecl); ok {
				switch function.Name.Name {
				case "modelsSettingsSection":
					section = function
				case "remoteServiceRow", "modelPagePrototypeSection", "modelPagePrototypeCustomServices":
					t.Errorf("%s: %s is a second model-page implementation; use remoteProviderCards", file.path, function.Name.Name)
				}
			}
			if declaration, ok := declaration.(*ast.GenDecl); ok && declaration.Tok.String() == "type" {
				for _, spec := range declaration.Specs {
					typeSpec, ok := spec.(*ast.TypeSpec)
					if !ok || typeSpec.Name.Name != "settingsDialogViewState" {
						continue
					}
					structure, ok := typeSpec.Type.(*ast.StructType)
					if !ok {
						continue
					}
					fields := map[string]bool{}
					for _, field := range structure.Fields.List {
						for _, name := range field.Names {
							fields[name.Name] = true
						}
					}
					if !fields["Models"] {
						t.Errorf("%s: settingsDialogViewState has no shared Models state", file.path)
					}
					if fields["Remote"] {
						t.Errorf("%s: settingsDialogViewState still has a separate language-models state; use Models", file.path)
					}
				}
			}
		}
	}
	if section == nil {
		t.Fatal("modelsSettingsSection is missing")
	}
	calls := map[string]bool{}
	ast.Inspect(section, func(node ast.Node) bool {
		call, ok := node.(*ast.CallExpr)
		if ok {
			calls[expressionPath(call.Fun)] = true
		}
		return true
	})
	if !calls["remoteProviderCards"] {
		t.Error("modelsSettingsSection must render services with remoteProviderCards")
	}
	for _, legacy := range []string{"remoteServiceRow", "modelPagePrototypeSection"} {
		if calls[legacy] {
			t.Errorf("modelsSettingsSection calls %s instead of the shared card renderer", legacy)
		}
	}
}
