package taskcommand

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// privateFolders reads the list the plugin has for its file tools. That one
// has the system's folders too, which every program needs to read.
func privateFolders(file string, system []string) ([]string, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var all, private []string
	if err := json.Unmarshal(data, &all); err != nil {
		return nil, err
	}
	for _, path := range all {
		if !slices.ContainsFunc(system, func(folder string) bool { return strings.EqualFold(filepath.Clean(path), filepath.Clean(folder)) }) {
			private = append(private, path)
		}
	}
	if len(private) == 0 {
		return nil, errors.New("no private folders to protect")
	}
	return private, nil
}

// within is a private folder that holds dir or is in it, or "".
func within(private []string, dir string) string {
	key := func(path string) string { return strings.ToLower(filepath.Clean(path)) + string(filepath.Separator) }
	for _, path := range private {
		if strings.HasPrefix(key(path), key(dir)) || strings.HasPrefix(key(dir), key(path)) {
			return path
		}
	}
	return ""
}
