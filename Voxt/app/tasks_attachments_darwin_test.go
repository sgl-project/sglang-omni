package main

import (
	"strings"
	"testing"
)

func TestTaskPDFInput(t *testing.T) {
	text, problem := readTaskFiles([]string{"testdata/rewrite-box/text.pdf"})
	if problem != "" || !strings.Contains(text, "Sixth line") {
		t.Fatalf("PDF %q: %s", text, problem)
	}
}
