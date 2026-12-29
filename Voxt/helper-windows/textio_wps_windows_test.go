//go:build windows

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

func TestTrimParagraphMark(t *testing.T) {
	tests := []struct{ text, kept string }{
		{"请在周五之前把季度报告发给我，谢谢。\r", "请在周五之前把季度报告发给我，谢谢。"},
		{"in a cell\r\a", "in a cell"},
		{"单元格文字\r", "单元格文字"},
		{"first\rsecond\r", "first\rsecond"},
		{"mid-sentence", "mid-sentence"},
		{"\r", ""},
	}
	for _, test := range tests {
		if kept := trimParagraphMark(test.text); kept != test.kept {
			t.Errorf("trimParagraphMark(%q) = %q, want %q", test.text, kept, test.kept)
		}
	}
}

// A cell's mark is one position, though Word reads it as two characters:
// the selection ends where the mark starts, and keeps the cell's last letter.
func TestEndBeforeMark(t *testing.T) {
	tests := []struct {
		name             string
		start, markStart int64
		mark             string
		end              int64
		ok               bool
	}{
		{"paragraph", 33, 48, "\r", 48, true},
		{"cell", 49, 54, "\r\a", 54, true},
		{"a letter", 49, 53, "字", 0, false},
		{"the mark alone", 48, 48, "\r", 0, false},
	}
	for _, test := range tests {
		end, ok := endBeforeMark(test.start, test.markStart, test.mark)
		if end != test.end || ok != test.ok {
			t.Errorf("%s: endBeforeMark(%d, %d, %q) = %d, %v; want %d, %v", test.name, test.start, test.markStart, test.mark, end, ok, test.end, test.ok)
		}
	}
}

func TestNormalizeWordText(t *testing.T) {
	if got, want := normalizeWordText("one\rtwo\vthree\r\afour"), "one\ntwo\nthree\nfour"; got != want {
		t.Fatalf("normalizeWordText() = %q, want %q", got, want)
	}
}

// The COM calls take pointers as uintptr: without uintptrescapes, what they
// point to may move with the goroutine's stack before the method reads it.
func TestCOMCallsKeepTheirPointers(t *testing.T) {
	file, err := parser.ParseFile(token.NewFileSet(), "automation_windows.go", nil, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{"call": false, "output": false}
	for _, declaration := range file.Decls {
		function, ok := declaration.(*ast.FuncDecl)
		if !ok || function.Recv == nil || function.Doc == nil {
			continue
		}
		if _, listed := want[function.Name.Name]; listed {
			want[function.Name.Name] = hasDirective(function.Doc, "//go:uintptrescapes")
		}
	}
	for name, found := range want {
		if !found {
			t.Errorf("comObject.%s has no //go:uintptrescapes", name)
		}
	}
}

func hasDirective(group *ast.CommentGroup, directive string) bool {
	for _, comment := range group.List {
		if comment.Text == directive {
			return true
		}
	}
	return false
}
