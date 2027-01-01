package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"
)

func taskVideoThumbnail(dir, path string) *taskCoverBitmap {
	info := taskVideoInfo(dir, path)
	if info == nil || !taskPreviewable(path) {
		return nil
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil
	}
	defer root.Close()
	src, err := root.OpenFile(path, os.O_RDONLY|unix.O_NONBLOCK|unix.O_NOFOLLOW, 0)
	if err != nil {
		return nil
	}
	defer src.Close()
	if opened, err := src.Stat(); err != nil || !os.SameFile(opened, info) || opened.Mode() != info.Mode() || opened.Size() != info.Size() {
		return nil
	}
	tmp, err := os.MkdirTemp("", "voxt-video-")
	if err != nil {
		return nil
	}
	defer os.RemoveAll(tmp)
	// Give Quick Look a private copy-on-write snapshot from the verified descriptor.
	// If cloning is unsupported, leave the original file row available.
	input := filepath.Join(tmp, "video"+filepath.Ext(path))
	if err := unix.Fclonefileat(int(src.Fd()), unix.AT_FDCWD, input, 0); err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	if err := exec.CommandContext(ctx, "/usr/bin/qlmanage", "-t", "-s", "320", "-o", tmp, input).Run(); err != nil {
		return nil
	}
	now := taskVideoInfo(dir, path)
	if now == nil || !os.SameFile(info, now) || now.Size() != info.Size() || !now.ModTime().Equal(info.ModTime()) {
		return nil
	}
	out, err := os.OpenFile(input+".png", os.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK, 0)
	if err != nil {
		return nil
	}
	defer out.Close()
	if stat, err := out.Stat(); err != nil || !stat.Mode().IsRegular() {
		return nil
	}
	return taskVideoPNG(out)
}
