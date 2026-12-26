package harness

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// The SDK plugin and Voxt's own backup reader must agree. Keep these
// independent of the task directory and the user's write approval setting.
func privatePaths() ([]string, error) {
	if runtime.GOOS != "darwin" {
		return nil, nil
	}
	home, err := os.UserHomeDir()
	if err != nil || !filepath.IsAbs(home) || filepath.Clean(home) == "/" {
		return nil, errors.New("cannot determine the task user's home")
	}
	home, err = filepath.EvalSymlinks(home)
	if err != nil {
		return nil, err
	}
	paths := []string{
		".ssh", ".gnupg", ".aws", ".kube", ".config/gh", ".config/gcloud", ".netrc", ".git-credentials",
		"Library/Application Support/Voxt/ChromeBridge", "Library/Application Support/Voxt/TaskBrowser", "Library/Keychains", "Library/Cookies", "Library/Safari", "Library/Containers/com.apple.Safari", "Library/Mail",
	}
	for _, browser := range []string{
		"Google/Chrome", "Google/Chrome Beta", "Google/Chrome Canary", "Google/Chrome Dev",
		"Google/Chrome for Testing", "Chromium", "Microsoft Edge", "Microsoft Edge Beta", "Microsoft Edge Dev", "Microsoft Edge Canary",
		"BraveSoftware/Brave-Browser", "BraveSoftware/Brave-Browser-Beta", "BraveSoftware/Brave-Browser-Nightly",
		"Vivaldi", "com.operasoftware.Opera", "com.operasoftware.OperaGX", "Opera", "Firefox", "Arc", "com.apple.Safari",
	} {
		paths = append(paths, "Library/Application Support/"+browser, "Library/Caches/"+browser)
	}
	for i, p := range paths {
		paths[i] = filepath.Join(home, p)
	}
	return paths, nil
}

// macOS also exposes home directories under its writable data volume.
func macDataPath(path string) string {
	path = strings.ToLower(path) + "/"
	if strings.HasPrefix(path, "/system/volumes/data/") {
		return strings.TrimPrefix(path, "/system/volumes/data")
	}
	return path
}

// Refuse a folder snapshot that would include a protected tree, as well as
// individual file versions inside one. Match case-insensitive Mac volumes.
func checkBackupPath(path string, folder bool) error {
	paths, err := privatePaths()
	if err != nil || len(paths) == 0 {
		return err
	}
	actual, err := filepath.EvalSymlinks(path)
	if err != nil {
		return err
	}
	actual = macDataPath(actual)
	for _, root := range paths {
		prefix := macDataPath(root)
		if strings.HasPrefix(actual, prefix) || folder && strings.HasPrefix(prefix, actual) {
			return os.ErrPermission
		}
	}
	return nil
}

func writePrivatePaths(dir string) error {
	paths, err := privatePaths()
	if err != nil {
		return err
	}
	data, err := json.Marshal(paths)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "private.json"), data, 0600)
}
