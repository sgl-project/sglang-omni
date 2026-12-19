package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// Without a named output, check only explicit requests to create a file.
var newFileRequest = regexp.MustCompile(`(?:^|[，,。；;])\s*(?:(?:帮我|请你?|给我)(?:先|再)?(?:新建|创建|建一个)[^，,。；;！？]{0,24}文件|(?:把|将)?(?:行数|结果|数字|统计结果)?写进一个新文件)`)

func unconfirmedFile(dir string, now harness.Snapshot) bool {
	if dir == "" || len(now.Words) == 0 {
		return false
	}
	requested := newFileRequest.MatchString(now.Words[0])
	named := singleFile(now.Result)
	if named == "" {
		named = singleFile(now.Words[0])
	}
	if !requested && named == "" {
		return false
	}

	// A command may produce an unspecified file. It cannot confirm an
	// explicit write or patch destination that is missing at turn end.
	var declared, other bool
	confirmed := func(name string) bool {
		if named != "" && !strings.EqualFold(filepath.Base(name), named) {
			// The request may have named an input rather than the new file.
			other = other || requested && regularOutput(dir, name)
			return false
		}
		declared = true
		return regularOutput(dir, name)
	}
	for _, step := range now.Steps {
		if !step.Done || step.Failed {
			continue
		}
		switch step.Tool {
		case "write", "apply_patch":
			var arg struct {
				Path  string `json:"file_path"`
				Patch string `json:"input"`
			}
			if json.Unmarshal([]byte(step.Input), &arg) != nil {
				continue
			}
			if step.Tool == "write" {
				if arg.Path != "" && confirmed(arg.Path) {
					return false
				}
				continue
			}
			for line := range strings.SplitSeq(arg.Patch, "\n") {
				name, output := strings.CutPrefix(line, "*** Add File: ")
				if !output {
					name, output = strings.CutPrefix(line, "*** Move to: ")
				}
				if output && confirmed(strings.TrimSpace(name)) {
					return false
				}
			}
		case "bash", "edit":
			other = true
		}
	}
	return declared || requested && !other
}

func regularOutput(dir, name string) bool {
	if name == "" {
		return false
	}
	if !filepath.IsAbs(name) {
		name = filepath.Join(dir, name)
	}
	info, err := os.Lstat(name)
	return err == nil && info.Mode().IsRegular()
}
