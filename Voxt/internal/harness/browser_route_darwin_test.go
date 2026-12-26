package harness

import (
	"net"
	"os"
	"path/filepath"
	"testing"
)

func TestBrowserBridgePreflight(t *testing.T) {
	t.Setenv("TMPDIR", "/tmp")
	t.Setenv("HOME", t.TempDir())
	dir := filepath.Join(os.Getenv("HOME"), "Library/Application Support/Voxt/ChromeBridge")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "bridge.sock")
	listener, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	for _, tc := range []struct {
		mode        os.FileMode
		words, want string
	}{
		{0666, "Use Chrome to check Gmail", "missing"},
		{0666, "查看 Gmail 收件箱", "missing"},
		{0666, "Check my Outlook inbox", "missing"},
		{0666, "Check Gmail API tests", ""},
		{0666, "Translate 'Check Gmail' into French", ""},
		{0600, "Check my Outlook inbox", ""},
		{0600, "Use Chrome to check Gmail", ""},
		{0600, "Open https://example.org/archive", ""},
		{0600, "Open https://example.org/ and do not fill the form", ""},
		{0600, "用我的 Chrome 查 Gmail，不要发送邮件", ""},
		{0600, "Check the Gmail API", ""},
		{0600, "Use Chrome to open https://example.org/?q=x", "readonly"},
		{0600, "请用我的 Chrome 打开 http://example.org/", "readonly"},
		{0600, "请用 Safari 打开 http://example.org/", ""},
		{0600, "Read the signed-in page", ""},
	} {
		if err := os.Chmod(path, tc.mode); err != nil {
			t.Fatal(err)
		}
		if got := BrowserProblem(tc.words, true, true); got != tc.want {
			t.Errorf("%s: got %q want %q", tc.words, got, tc.want)
		}
	}
}
