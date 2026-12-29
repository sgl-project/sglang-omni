package main

import (
	"bytes"
	"cmp"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Created only by a successful, unshared final scan. Never stored in history.
type taskImageSet struct {
	dir  string
	turn time.Time
	read map[string]func() *taskCoverBitmap
}

func (item *taskItem) currentImages() *taskImageSet {
	if s := item.images; s != nil && item.dir == s.dir && item.snap.Started.Equal(s.turn) && taskGives(item.snap) {
		return s
	}
	return nil
}

func (s *taskImageSet) allows(path string) bool {
	return runtime.GOOS != "windows" || (s != nil && s.read[path] != nil)
}

type taskLocalCoverKey struct {
	id, path string
	turn     time.Time
}

func taskLocalPaths(dir, home string, files []foldersnap.Change) map[string]string {
	var paths map[string]string
	for _, file := range files[:min(len(files), taskFilesMax)] {
		path := cmp.Or(file.To, file.Path)
		if file.Kind == foldersnap.Deleted || !taskPreviewable(path) || !filepath.IsLocal(path) {
			continue
		}
		if paths == nil {
			paths = make(map[string]string)
		}
		paths[path] = homeShort(filepath.Join(dir, path), home)
	}
	return paths
}

func (a *app) taskLocalCover(id, path string) (*taskCoverBitmap, bool) {
	item := a.task(id)
	if item == nil {
		return nil, false
	}
	cover, ok := a.localCovers[taskLocalCoverKey{id, path, item.snap.Started}]
	return cover.image, ok && cover.image == nil
}

func taskVideoChanged(item *taskItem, path string) bool {
	return item != nil && !item.snap.State.Busy() && filepath.IsLocal(filepath.FromSlash(path)) &&
		filepath.ToSlash(filepath.Clean(filepath.FromSlash(path))) == path &&
		slices.ContainsFunc(item.files, func(f foldersnap.Change) bool {
			return f.Kind != foldersnap.Deleted && cmp.Or(f.To, f.Path) == path
		})
}

func (a *app) loadTaskLocalCover(id, path string) { a.requestTaskPreview(id, path, true) }

var previewSlots = make(chan struct{}, 3)

func (a *app) requestTaskPreview(id, path string, manual bool) {
	item := a.task(id)
	if !taskPreviewable(path) || !taskVideoChanged(item, path) {
		return
	}
	images := item.currentImages()
	if !images.allows(path) || item.finderOnly[path] || (images != nil && images.dir != a.prefs.Features.TaskDir) {
		return
	}
	key := taskLocalCoverKey{id, path, item.snap.Started}
	if _, ok := a.localCovers[key]; ok {
		return
	}
	if a.localCovers == nil {
		a.localCovers = make(map[taskLocalCoverKey]taskCover)
	}
	var ready taskLocalCoverKey
	pending := 0
	for k, c := range a.localCovers {
		if c.image == nil {
			pending++
		} else {
			ready = k
		}
	}
	if pending >= 12 {
		return
	}
	if len(a.localCovers) >= 16 {
		delete(a.localCovers, ready)
	}
	a.localCovers[key] = taskCover{}
	dir := item.dir
	a.async(func() {
		previewSlots <- struct{}{}
		defer func() { <-previewSlots }()
		var img *taskCoverBitmap
		if images != nil {
			img = images.read[path]()
		} else {
			img = taskVideoThumbnail(dir, path)
		}
		a.post(func() {
			delete(a.localCovers, key)
			if a.task(id) != item || item.currentImages() != images || (images != nil && images.dir != a.prefs.Features.TaskDir) || item.finderOnly[path] || item.dir != dir || item.snap.Started != key.turn || !taskVideoChanged(item, path) {
				return
			}
			if img == nil {
				if manual {
					a.toast(i18n.T("Could not load the local file preview."))
				}
			} else {
				a.localCovers[key] = taskCover{image: img}
			}
			if w := a.panel.win.w; w != nil {
				w.Invalidate()
			}
		})
	})
}

// The selected root can be a symlink, but nothing below it may redirect the preview.
func taskVideoInfo(dir, path string) os.FileInfo {
	if !filepath.IsAbs(dir) || !filepath.IsLocal(path) || filepath.Clean(path) != path {
		return nil
	}
	root, err := foldersnap.ResolvePath(dir)
	if err != nil {
		return nil
	}
	full := filepath.Join(root, path)
	if resolved, err := foldersnap.ResolvePath(full); err != nil || resolved != full {
		return nil
	}
	info, err := os.Lstat(full)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 != 0 || info.Size() <= 0 || info.Size() > 2<<30 {
		return nil
	}
	return info
}

func taskVideoPNG(r io.Reader) *taskCoverBitmap {
	const limit = 2 << 20
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil || len(data) > limit {
		return nil
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width > 640 || cfg.Height > 640 {
		return nil
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	return newTaskCoverBitmap(img)
}
