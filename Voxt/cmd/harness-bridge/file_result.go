package main

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// Limit observation to a single existing file named in the request. Speech can spell a dot as 点.
var fileName = regexp.MustCompile(`[a-zA-Z0-9_-]+[.点][a-zA-Z][a-zA-Z0-9]*`)
var editRequest = regexp.MustCompile(`(?i)改成|改为|修改|更新|替换|写入|覆盖|\b(change|edit|update|replace|overwrite|set)\b`)
var editClaim = regexp.MustCompile(`(?i)^(?:我?已(?:经)?(?:[^，。！？\n]*(?:改成|改为)|修改|更新|替换|写入|覆盖)|(?:I(?:'ve| have)? )?(?:changed|edited|updated|replaced|overwrote)\b)`)

func singleFile(words string) string {
	if strings.ContainsAny(words, "/\\") {
		return ""
	}
	words = strings.TrimSuffix(strings.TrimSpace(words), ".")
	names := fileName.FindAllString(words, 2)
	if len(names) != 1 || strings.Contains(words, "."+names[0]) || strings.Contains(words, names[0]+".") {
		return ""
	}
	name := names[0]
	if strings.Contains(name, "点") {
		name = strings.ToLower(strings.Replace(name, "点", ".", 1))
	}
	return name
}

func editTarget(dir, words string) os.FileInfo {
	if dir == "" || !editRequest.MatchString(words) {
		return nil
	}
	name := singleFile(words)
	if name == "" {
		return nil
	}
	info, err := os.Lstat(filepath.Join(dir, name))
	if err != nil || !info.Mode().IsRegular() {
		return nil
	}
	return info
}

// Unchanged metadata cannot distinguish a missed edit from an already correct file.
func (one *task) result(dir, answer string, steps []harness.Step) (string, string) {
	say, show := harness.Split(answer)
	before := one.before
	if before == nil {
		return say, show
	}
	// A completion can follow a heading or a short spoken introduction.
	claim := ""
	inCode := false
	claimsEdit := func(line string) bool {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "```") {
			inCode = !inCode
			return false
		}
		if inCode || !editClaim.MatchString(line) || !strings.EqualFold(singleFile(line), before.Name()) {
			return false
		}
		claim = line
		return true
	}
	for line := range strings.SplitSeq(say, "\n") {
		claimsEdit(line)
	}
	lines := strings.Split(show, "\n")
	kept := slices.DeleteFunc(lines, claimsEdit)
	if claim == "" {
		return say, show
	}
	// A quoted instruction or remote operation may mention an unrelated local file.
	if !slices.ContainsFunc(steps, func(step harness.Step) bool {
		return step.Tool == "read" && step.Done && !step.Failed && strings.EqualFold(strings.TrimPrefix(step.Detail, "./"), before.Name())
	}) {
		return say, show
	}
	after, err := os.Lstat(filepath.Join(dir, before.Name()))
	if err != nil || !os.SameFile(before, after) || before.Size() != after.Size() || before.Mode() != after.Mode() || !before.ModTime().Equal(after.ModTime()) {
		return say, show
	}
	if len(kept) != len(lines) {
		show = strings.TrimLeft(strings.Join(kept, "\n"), "\n")
	}
	if strings.HasPrefix(claim, "已") || strings.HasPrefix(claim, "我") {
		return "没观察到这个文件有变化，无法确认这次修改。请核对文件内容。", show
	}
	return "I couldn't confirm a change to this file. Please check its contents.", show
}
