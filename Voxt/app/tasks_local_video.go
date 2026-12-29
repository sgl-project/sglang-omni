package main

import (
	"path/filepath"
	"runtime"
	"strings"
)

// Quick Look is only available on macOS. Other platforms retain the file row.
func taskLocalVideo(path string) bool {
	if runtime.GOOS != "darwin" {
		return false
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".mov", ".mp4", ".m4v", ".webm", ".mkv", ".avi":
		return true
	}
	return false
}

func taskDocumentPreview(path string) bool {
	if runtime.GOOS == "windows" {
		switch strings.ToLower(filepath.Ext(path)) {
		case ".png", ".jpg", ".jpeg", ".gif":
			return true
		}
	}
	if runtime.GOOS != "darwin" {
		return false
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".tiff", ".pdf":
		return true
	}
	return false
}
func taskPreviewable(path string) bool { return taskLocalVideo(path) || taskDocumentPreview(path) }
