package main

import (
	"path/filepath"
	"runtime"
	"strings"
)

// A task may work in a child or sibling folder, never the user's whole
// home or an entire drive. The same test runs again on resolved names
// before a send, off the UI thread.
func taskFolderAllowed(dir, home string) bool {
	dir, home = filepath.Clean(dir), filepath.Clean(home)
	if !filepath.IsAbs(dir) || !filepath.IsAbs(home) || dir == filepath.Dir(dir) {
		return false
	}
	if !strings.EqualFold(filepath.VolumeName(dir), filepath.VolumeName(home)) {
		return true
	}
	rel, err := filepath.Rel(dir, home)
	return err == nil && (rel == ".." || strings.HasPrefix(filepath.ToSlash(rel), "../"))
}

// A file with an arbitrary shell association can execute code on Windows
// even if its file mode has no execute bits. Unknown types, shortcuts,
// scripts and programs can still be revealed in Explorer.
func taskDocumentPath(path string) bool {
	return runtime.GOOS != "windows" || windowsDocumentPath(filepath.ToSlash(path))
}

func windowsDocumentPath(path string) bool {
	if strings.ContainsAny(path, ":\x00") || strings.HasSuffix(path, ".") || strings.HasSuffix(path, " ") {
		return false
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".log", ".rtf", ".pdf",
		".docx", ".xlsx", ".pptx", ".odt", ".odp", ".ods", ".epub",
		".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".avif",
		".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aac", ".mp4", ".mkv", ".webm", ".mov":
		return true
	}
	return false
}

func taskSystemPath(path, fromRoot string) bool {
	if runtime.GOOS != "windows" {
		return false
	}
	// A write to a startup location, script or executable cannot inherit
	// an ordinary document's approval. Keep this separate from the menu.
	if strings.HasPrefix(filepath.VolumeName(path), "\\\\") || strings.Contains(fromRoot, ":") ||
		strings.HasSuffix(fromRoot, ".") || strings.HasSuffix(fromRoot, " ") {
		return true
	}
	for _, dir := range []string{"/windows/", "/program files/", "/program files (x86)/", "/programdata/"} {
		if strings.HasPrefix(fromRoot, dir) {
			return true
		}
	}
	for _, dir := range []string{"/appdata/", "/start menu/programs/startup/", "/windows powershell/",
		"/windowspowershell/", "/powershell/", "/.vscode/extensions/", "/.config/powershell/"} {
		if strings.Contains(fromRoot, dir) {
			return true
		}
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".exe", ".com", ".scr", ".pif", ".cmd", ".bat", ".msi", ".msix", ".msp", ".dll", ".cpl",
		".lnk", ".url", ".scf", ".hta", ".reg", ".inf", ".ps1", ".psm1", ".psd1", ".ps1xml",
		".vbs", ".vbe", ".wsf", ".wsh", ".js", ".jse", ".sh", ".command", ".jar", ".py", ".pyw":
		return true
	}
	return false
}
