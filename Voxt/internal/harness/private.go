package harness

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// protectsFiles is whether the plugin keeps tasks from private files here:
// on macOS and Windows.
const protectsFiles = runtime.GOOS == "darwin" || runtime.GOOS == "windows"

// The SDK plugin and Voxt's own backup reader must agree. Keep these
// independent of the task directory and the user's write approval setting.
func privatePaths() ([]string, error) {
	if !protectsFiles {
		return nil, nil
	}
	home, err := os.UserHomeDir()
	if err != nil || !filepath.IsAbs(home) || filepath.Dir(home) == home {
		return nil, errors.New("cannot determine the task user's home")
	}
	home, err = foldersnap.RealPath(home)
	if err != nil {
		return nil, err
	}
	if runtime.GOOS == "windows" {
		return windowsPrivatePaths(home), nil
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

// windowsPrivatePaths is the same for Windows: keys and sign-ins, the
// system's stored credentials, mail, and each browser's profiles and caches.
func windowsPrivatePaths(home string) []string {
	local, roaming := filepath.Join(home, "AppData", "Local"), filepath.Join(home, "AppData", "Roaming")
	paths := []string{
		".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", `.config\gh`, `.config\gcloud`, ".netrc", "_netrc", ".git-credentials",
		filepath.Join(roaming, "GitHub CLI"), filepath.Join(roaming, "gcloud"), filepath.Join(roaming, "gnupg"),
		filepath.Join(roaming, "Microsoft", "Credentials"), filepath.Join(local, "Microsoft", "Credentials"),
		filepath.Join(roaming, "Microsoft", "Protect"), filepath.Join(roaming, "Microsoft", "Crypto"),
		filepath.Join(local, "Microsoft", "Windows", "INetCookies"), filepath.Join(local, "Microsoft", "Windows", "INetCache"),
		filepath.Join(local, "Microsoft", "Outlook"), filepath.Join(local, "Comms"), filepath.Join(roaming, "Thunderbird"),
		filepath.Join(local, "Packages", "microsoft.windowscommunicationsapps_8wekyb3d8bbwe"),
		filepath.Join(local, "Voxt", "TaskBrowser"), filepath.Join(local, "Voxt", "ChromeBridge"),
		filepath.Join(roaming, "Opera Software"), filepath.Join(roaming, "Mozilla", "Firefox"),
		filepath.Join(local, "Packages", "TheBrowserCompany.Arc_ttt1ap7aakyb4"),
	}
	for _, browser := range []string{
		`Google\Chrome`, `Google\Chrome Beta`, `Google\Chrome Dev`, `Google\Chrome SxS`, `Google\Chrome for Testing`, "Chromium",
		`Microsoft\Edge`, `Microsoft\Edge Beta`, `Microsoft\Edge Dev`, `Microsoft\Edge SxS`,
		`BraveSoftware\Brave-Browser`, `BraveSoftware\Brave-Browser-Beta`, `BraveSoftware\Brave-Browser-Nightly`,
		"Vivaldi", "Opera Software", `Mozilla\Firefox`,
	} {
		paths = append(paths, filepath.Join(local, browser))
	}
	for i, p := range paths {
		if !filepath.IsAbs(p) {
			paths[i] = filepath.Join(home, p)
		}
	}
	return paths
}

// macOS also exposes home directories under its writable data volume.
// Both systems name files without regard to case.
func macDataPath(path string) string {
	if runtime.GOOS == "windows" {
		return strings.ToLower(path) + `\`
	}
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
	actual, err := foldersnap.RealPath(path)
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
