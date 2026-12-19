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

func TestMissingNamedOutput(t *testing.T) {
	dir := t.TempDir()
	patch := harness.Step{Tool: "apply_patch", Done: true, Input: `{"input":"*** Begin Patch\n*** Add File: trip.txt\n+test\n*** End Patch"}`}
	list := harness.Step{Tool: "bash", Done: true, Detail: "ls"}
	now := harness.Snapshot{Words: []string{"Write three travel tips in trip.txt, one per line. Ask me for the city before writing."}, Result: "Created trip.txt.", Steps: []harness.Step{list, patch}}
	if !unconfirmedFile(dir, now) {
		t.Error("a listing cannot confirm the missing output")
	}
	now.Steps = []harness.Step{patch, list}
	if !unconfirmedFile(dir, now) {
		t.Error("a later listing cannot confirm the missing output")
	}
	now.Steps = []harness.Step{list}
	if unconfirmedFile(dir, now) {
		t.Error("no declared output from the shell")
	}
	now.Steps = []harness.Step{patch}
	now.Words, now.Result = []string{"Run a check"}, "The check passed."
	if unconfirmedFile(dir, now) {
		t.Error("temporary output unrelated to the result")
	}
	now.Words, now.Result = []string{"创建一个文件。"}, "已创建 trip.txt。"
	if !unconfirmedFile(dir, now) {
		t.Error("missing output named only in the result")
	}
	now.Words, now.Result = []string{"Please create a file named trip.txt."}, "Done."
	now.Steps = []harness.Step{list, {Tool: "write", Done: true, Input: `{"file_path":"trip.txt"}`}}
	if !unconfirmedFile(dir, now) {
		t.Error("missing output named only in the request")
	}
	if err := os.WriteFile(filepath.Join(dir, "trip.txt"), []byte("ok"), 0600); err != nil {
		t.Fatal(err)
	}
	if unconfirmedFile(dir, now) {
		t.Error("output exists")
	}
	now.Words = []string{"请创建一个文件，参考 source.txt。"}
	now.Steps = []harness.Step{patch}
	if unconfirmedFile(dir, now) {
		t.Error("the named file can be an input")
	}
	now.Result = "已创建 final.txt。"
	now.Steps = append(now.Steps, harness.Step{Tool: "write", Done: true, Input: `{"file_path":"final.txt"}`})
	if !unconfirmedFile(dir, now) {
		t.Error("another file cannot confirm a missing named output")
	}
}
