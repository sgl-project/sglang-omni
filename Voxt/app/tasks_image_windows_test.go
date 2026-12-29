package main

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap/snaptest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func imageWriteStep(name string) harness.Step {
	b, _ := json.Marshal(map[string]string{"file_path": name})
	return harness.Step{Tool: "write", Input: string(b), Done: true}
}

func testImageFile(t *testing.T, format string, w, h int) []byte {
	t.Helper()
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(im, im.Bounds(), image.NewUniform(color.RGBA{255, 0, 255, 255}), image.Point{}, draw.Src)
	var b bytes.Buffer
	var err error
	switch format {
	case "jpg":
		err = jpeg.Encode(&b, im, nil)
	case "gif":
		err = gif.Encode(&b, im, nil)
	default:
		err = png.Encode(&b, im)
	}
	if err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestTaskWindowsImageFormats(t *testing.T) {
	for _, ext := range []string{"png", "jpg", "gif"} {
		buf := testImageFile(t, ext, 920, 640)
		img := decodeTaskImage("picture."+ext, buf)
		if img == nil {
			t.Fatal(ext)
		}
		if w, h := img.Size(); w != 368 || h != 256 {
			t.Fatal(ext, w, h)
		}
		if decodeTaskImage("picture."+ext, buf[:len(buf)/2]) != nil {
			t.Fatal("truncated", ext)
		}
	}
	tiny := decodeTaskImage("photo.JPEG", testImageFile(t, "jpg", 17, 5))
	if tiny == nil {
		t.Fatal("small JPEG")
	}
	if w, h := tiny.Size(); w != 17 || h != 5 {
		t.Fatal(w, h)
	}
	for name, data := range map[string][]byte{
		"broken.png": []byte("not an image"), "mismatch.jpg": testImageFile(t, "png", 4, 4),
		"wrong.svg": testImageFile(t, "png", 4, 4), "wide.png": testImageFile(t, "png", 8193, 1),
		"area.gif": []byte("GIF89a\x00\x10\x00\x10\x00\x00\x00"),
	} {
		if decodeTaskImage(name, data) != nil {
			t.Fatal(name)
		}
	}
}

func TestTaskWindowsImageScope(t *testing.T) {
	dir := t.TempDir()
	put := func(path string, data []byte) string {
		t.Helper()
		p := filepath.Join(dir, path)
		if err := os.MkdirAll(filepath.Dir(p), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, data, 0600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	buf := testImageFile(t, "png", 64, 32)
	put("untouched.png", buf)
	put("edited.png", []byte("prior"))
	before := scanTaskFolder(dir)
	if before.files == nil {
		t.Fatal("missing baseline")
	}
	put("other.png", buf)
	changed := put("edited.png", buf)
	nested := put("子/新图.png", buf)
	edit := imageWriteStep(changed)
	edit.Tool = "edit"
	steps := []harness.Step{edit, imageWriteStep("子\\新图.png"), imageWriteStep("untouched.png")}
	for _, s := range []harness.Step{{Tool: "write", Failed: true, Done: true}, {Tool: "edit", Denied: true, Done: true}, {Tool: "read", Done: true}, {Tool: "write"}, {Tool: "bash", Done: true}} {
		s.Input = imageWriteStep("other.png").Input
		steps = append(steps, s)
	}
	pins := pinTaskImages(dir, before.root, steps)
	defer func() { pins.close() }()
	now, err := foldersnap.Look(dir, taskFilesMost)
	if err != nil {
		t.Fatal(err)
	}
	turn := time.Now()
	set, files := pins.changed(dir, turn, before, now, foldersnap.Diff(before.files, now))
	if !set.allows("子/新图.png") || !set.allows("edited.png") || set.allows("untouched.png") || set.allows("other.png") {
		t.Fatalf("scope: %d pins, files %+v", len(pins), files)
	}
	item := &taskItem{dir: dir, files: files, images: set, snap: harness.Snapshot{Started: turn, State: harness.Waiting, Result: "Done"}}
	if !taskVideoChanged(item, "子/新图.png") || item.currentImages() != set {
		t.Fatal("nested result missing")
	}
	for _, state := range []harness.State{harness.Working, harness.Stopped, harness.Failed} {
		item.snap.State = state
		if item.currentImages() != nil {
			t.Fatal(state)
		}
	}
	item.snap.State = harness.Waiting
	item.snap.Started = turn.Add(time.Second)
	if item.currentImages() != nil {
		t.Fatal("stale turn")
	}
	item.snap.Started = turn
	item.dir = t.TempDir()
	if item.currentImages() != nil {
		t.Fatal("wrong folder")
	}
	pins.close()
	pins = nil
	for _, name := range []string{"子/新图.png", "edited.png"} {
		if set.read[name]() == nil {
			t.Fatalf("cannot read %q", name)
		}
	}
	stat, err := os.Stat(nested)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(nested, nested+".old"); err != nil {
		t.Fatal(err)
	}
	put("子/新图.png", buf)
	if err := os.Chtimes(nested, stat.ModTime(), stat.ModTime()); err != nil {
		t.Fatal(err)
	}
	if set.read["子/新图.png"]() != nil {
		t.Fatal("file replaced between scan and preview")
	}
	if err := os.Remove(changed); err != nil {
		t.Fatal(err)
	}
	if set.read["edited.png"]() != nil {
		t.Fatal("deleted file")
	}
}

func TestTaskWindowsImagePaths(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "chosen")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	root := scanTaskFolder(dir).root
	buf := testImageFile(t, "png", 2, 2)
	other := t.TempDir()
	target := filepath.Join(other, "a.png")
	if err := os.WriteFile(target, buf, 0600); err != nil {
		t.Fatal(err)
	}
	if err := snaptest.LinkDir(other, filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	separate := filepath.Join(other, "hard.png")
	if err := os.WriteFile(separate, buf, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(separate, filepath.Join(dir, "hard.png")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, filepath.Join(dir, "symlink.png")); err != nil {
		t.Log("file symlink not permitted, directory junction tested")
	}
	big := filepath.Join(dir, "big.png")
	if err := os.WriteFile(big, buf, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(big, taskImageBytes+1); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"../a.png", "/a.png", "a//b.png", "tmp/../a.png", "C:/a.png", "a.png:b.png", "NUL.png", "aux .photo.png", "com¹.jpeg", "CONOUT$.gif", "LPT1.jpg", "a /x.png", "x./a.gif", ".hidden.png", "a\u202e.png", "aux/a.png", "a\x00.png", "a\\b.png"} {
		if taskImageName(name) {
			t.Fatal("accepted", name)
		}
	}
	for _, name := range []string{"alias/a.png", "hard.png", "symlink.png", "big.png", "a.svg", "a.png.exe"} {
		if f, _ := openTaskImage(dir, name, root); f != nil {
			f.Close()
			t.Fatal(name)
		}
	}
	if err := os.Rename(dir, dir+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "a.png"), buf, 0600); err != nil {
		t.Fatal(err)
	}
	if f, _ := openTaskImage(dir, "a.png", root); f != nil {
		f.Close()
		t.Fatal("root replaced")
	}
}

func TestTaskWindowsImageCard(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.prefs.Features.TaskDir = t.TempDir()
	oldOpen, oldShow := openTaskDocument, revealInFinder
	t.Cleanup(func() { openTaskDocument, revealInFinder = oldOpen, oldShow })
	openTaskDocument = func(string) error { t.Error("external program"); return nil }
	revealInFinder = func(string) { t.Error("Explorer") }
	folderOf(t, a, map[string]string{"子/keep.txt": "existing"})
	item := send(t, a, tt, "Draw a picture")
	const path = "子/picture.png"
	folderOf(t, a, map[string]string{path: string(testImageFile(t, "png", 460, 320))})
	change(a, item, func(s *harness.Snapshot) { s.Steps = []harness.Step{imageWriteStep(path)} })
	answer(a, item, "Done")
	frames(tt)
	if cover, loading := a.taskLocalCover(item.id, path); cover == nil || loading {
		t.Fatalf("preview missing, files=%q authorized=%v", filesOf(item), item.currentImages().allows(path))
	}
	panel := openListedTask(t, a, tt, item)
	for _, scale := range []float32{1, 1.5, 2} {
		panel.SetScale(scale)
		frames(panel)
		im := panel.Image()
		n := 0
		for k := 0; k < len(im.Pix); k += 4 {
			px := im.Pix[k : k+4]
			if px[0] > 240 && px[1] < 15 && px[2] > 240 && px[3] > 240 {
				n++
			}
		}
		if !panel.HasText("picture.png") || n < int(4000*scale*scale) || n > int(6050*scale*scale) {
			t.Errorf("scale %.1f, %d picture pixels", scale, n)
		}
	}
	click(t, panel, "picture.png")
}

func TestTaskWindowsImageRetry(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.prefs.Features.TaskDir = t.TempDir()
	item := send(t, a, tt, "Draw a picture")
	const path = "incomplete.png"
	folderOf(t, a, map[string]string{path: "incomplete"})
	change(a, item, func(s *harness.Snapshot) { s.Steps = []harness.Step{imageWriteStep(path)} })
	answer(a, item, "Done")
	frames(tt)
	if !item.currentImages().allows(path) || len(a.localCovers) != 0 || toasted(a, tt, "Could not load the local file preview.") {
		t.Fatal("a failed automatic preview must leave a quiet retry")
	}
	a.loadTaskLocalCover(item.id, path)
	if len(a.localCovers) != 0 || !toasted(a, tt, "Could not load the local file preview.") {
		t.Fatal("manual preview failure did not report the error")
	}
}
