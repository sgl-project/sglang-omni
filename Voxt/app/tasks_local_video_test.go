package main

import (
	"bytes"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskLocalVideoChanged(t *testing.T) {
	item := &taskItem{id: "video", files: []foldersnap.Change{
		{Kind: foldersnap.Moved, Path: "old.mp4", To: "clip.MOV"},
		{Kind: foldersnap.Deleted, Path: "gone.mp4"},
		{Kind: foldersnap.New, Path: "../escape.mp4"},
	}}
	if !taskVideoChanged(item, "clip.MOV") || taskLocalVideo("clip.MOV") != (runtime.GOOS == "darwin") || taskLocalVideo("clip.mov.txt") {
		t.Fatal("wrong local video support")
	}
	for _, path := range []string{"old.mp4", "gone.mp4", "other.mp4", "../escape.mp4"} {
		if taskVideoChanged(item, path) {
			t.Fatal(path)
		}
	}
	a := &app{}
	a.tasks.items = []*taskItem{item}
	a.localCovers = map[taskLocalCoverKey]taskCover{{item.id, "clip.MOV", item.snap.Started}: {}}
	if _, loading := a.taskLocalCover(item.id, "clip.MOV"); !loading {
		t.Fatal("lost pending read")
	}
	item.snap.Started = time.Unix(123, 0)
	if img, loading := a.taskLocalCover(item.id, "clip.MOV"); img != nil || loading {
		t.Fatal("new turn reused an old cover")
	}
	item.snap.State = harness.Working
	if taskVideoChanged(item, "clip.MOV") {
		t.Fatal("working task")
	}
}

func TestTaskLocalVideoPaths(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "clip.mp4")
	if err := os.WriteFile(file, []byte("clip"), 0600); err != nil {
		t.Fatal(err)
	}
	if taskVideoInfo(dir, "clip.mp4") == nil {
		t.Fatal("regular video rejected")
	}
	for _, name := range []string{".", file, "missing.mp4", "../clip.mp4"} {
		if taskVideoInfo(dir, name) != nil {
			t.Fatal(name)
		}
	}
	if runtime.GOOS == "windows" {
		return
	}
	if err := os.Symlink(file, filepath.Join(dir, "link.mp4")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(dir, filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	if taskVideoInfo(dir, "link.mp4") != nil || taskVideoInfo(dir, "alias/clip.mp4") != nil {
		t.Fatal("symlink accepted")
	}
	if err := os.Chmod(file, 0700); err != nil {
		t.Fatal(err)
	}
	if taskVideoInfo(dir, "clip.mp4") != nil {
		t.Fatal("executable accepted")
	}
}

func TestTaskLocalVideoPNGLimits(t *testing.T) {
	for _, width := range []int{320, 641} {
		var b bytes.Buffer
		if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, width, 32))); err != nil {
			t.Fatal(err)
		}
		if (taskVideoPNG(bytes.NewReader(b.Bytes())) != nil) != (width == 320) {
			t.Fatal(width)
		}
		if taskVideoPNG(bytes.NewReader(b.Bytes()[:20])) != nil {
			t.Fatal("truncated PNG accepted")
		}
		if taskVideoPNG(bytes.NewReader(append(b.Bytes(), make([]byte, 2<<20)...))) != nil {
			t.Fatal("large PNG accepted")
		}
	}
}
