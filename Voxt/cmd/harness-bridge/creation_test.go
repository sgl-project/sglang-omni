package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestPatchCreationChecksTheOutput(t *testing.T) {
	dir := t.TempDir()
	now := harness.Snapshot{Words: []string{"请创建一个文件。"}, State: harness.Waiting, Result: "已经写好了。"}
	now.Steps = []harness.Step{{Tool: "apply_patch", Done: true, Input: `{"input":"*** Begin Patch\n*** Add File: plan.txt\n+test\n*** End Patch"}`}}
	if !unconfirmedFile(dir, now) {
		t.Fatal("missing output")
	}
	if err := os.WriteFile(filepath.Join(dir, "plan.txt"), []byte("test"), 0600); err != nil {
		t.Fatal(err)
	}
	if unconfirmedFile(dir, now) {
		t.Fatal("patch created the file")
	}
	now.Steps[0].Failed = true
	if !unconfirmedFile(dir, now) {
		t.Fatal("failed patch")
	}
	now.Steps[0].Failed = false
	now.Steps[0].Input = `{"input":"*** Begin Patch\n*** Update File: old.txt\n+*** Add File: plan.txt\n*** End Patch"}`
	if !unconfirmedFile(dir, now) {
		t.Fatal("patch text is not a created file")
	}
	now.Steps[0].Input = `{"input":"*** Begin Patch\n*** Update File: plan.txt\n*** Move to: final.txt\n@@\n-test\n+final\n*** End Patch"}`
	if !unconfirmedFile(dir, now) {
		t.Fatal("missing move destination")
	}
	if err := os.Rename(filepath.Join(dir, "plan.txt"), filepath.Join(dir, "final.txt")); err != nil {
		t.Fatal(err)
	}
	if unconfirmedFile(dir, now) {
		t.Fatal("patch moved the file into place")
	}
}
