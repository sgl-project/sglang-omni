package harness

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// FilePermission is scoped to a single operation and exact path. It never
// represents a directory grant or a grant for a shell command.
type FilePermission struct {
	Tool, Path string
}

// Document checks the full input of a matched top-level call. Reject
// duplicate keys, alternate path fields and unknown tool options. The
// caller checks executable and startup locations separately.
func (ask Ask) Document(home string) (file FilePermission, create bool) {
	if !ask.Matched || ask.Questions != nil || !filepath.IsAbs(home) || home == filepath.Dir(home) {
		return
	}
	step := ask.Step
	if step.Tool != "write" && step.Tool != "edit" || !json.Valid([]byte(step.Input)) {
		return
	}
	d := json.NewDecoder(strings.NewReader(step.Input))
	if token, _ := d.Token(); token != json.Delim('{') {
		return
	}
	seen := map[string]bool{}
	var path string
	for d.More() {
		key, _ := d.Token()
		k, _ := key.(string)
		if seen[k] {
			return
		}
		seen[k] = true
		v, _ := d.Token()
		s, ok := v.(string)
		if !ok {
			return
		}
		switch k {
		case "file_path":
			path = s
		case "sandbox_permissions":
			if s != "danger-full-access" {
				return
			}
		case "content":
			if step.Tool != "write" {
				return
			}
		case "new_string", "old_string":
			if step.Tool != "edit" {
				return
			}
		case "justification":
		default:
			return
		}
	}
	if !seen["sandbox_permissions"] || step.Tool == "write" && !seen["content"] || step.Tool == "edit" && (!seen["old_string"] || !seen["new_string"]) {
		return
	}
	if !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return
	}
	rel, err := filepath.Rel(home, path)
	if err != nil || !filepath.IsLocal(rel) {
		return
	}
	for _, part := range strings.Split(filepath.ToSlash(rel), "/") {
		if strings.HasPrefix(part, ".") || strings.EqualFold(part, "Library") || strings.Contains(part, ":") || strings.HasSuffix(strings.ToLower(part), ".app") {
			return
		}
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".txt", ".md", ".csv", ".tsv", ".rtf":
	default:
		return
	}
	// A missing leaf is fine for write. Never follow a link or accept an
	// inaccessible parent, a device, or an executable.
	parent, err := foldersnap.RealPath(filepath.Dir(path))
	if err != nil || !foldersnap.SamePath(parent, filepath.Dir(path)) {
		return
	}
	info, err := os.Lstat(path)
	create = errors.Is(err, fs.ErrNotExist) && step.Tool == "write"
	if !create && (err != nil || !info.Mode().IsRegular() || !singleLink(path, info) || !ownedByMe(path, info) || info.Mode().Perm()&0111 != 0) {
		return FilePermission{}, false
	}
	return FilePermission{step.Tool, path}, create
}
