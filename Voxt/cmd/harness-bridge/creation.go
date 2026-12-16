package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// Only an explicit request to create a file needs this check. The
// snapshot contains only this request's steps. Never look at file contents.
var newFileRequest = regexp.MustCompile(`(?:^|[，,。；;])\s*(?:(?:帮我|请你?|给我)(?:先|再)?(?:新建|创建|建一个)[^，,。；;！？]{0,24}文件|(?:把|将)?(?:行数|结果|数字|统计结果)?写进一个新文件)`)

func unconfirmedFile(dir string, now harness.Snapshot) bool {
	if dir == "" || len(now.Words) == 0 || !newFileRequest.MatchString(now.Words[0]) {
		return false
	}
	for _, step := range now.Steps {
		if !step.Done || step.Failed {
			continue
		}
		switch step.Tool {
		case "write":
			var arg struct {
				Path string `json:"file_path"`
			}
			if json.Unmarshal([]byte(step.Input), &arg) != nil || arg.Path == "" {
				continue
			}
			name := arg.Path
			if !filepath.IsAbs(name) {
				name = filepath.Join(dir, name)
			}
			if info, err := os.Lstat(name); err == nil && info.Mode().IsRegular() {
				return false
			}
		case "bash", "edit":
			// Another tool can create or move the output. Do not infer failure.
			return false
		}
	}
	return true
}
