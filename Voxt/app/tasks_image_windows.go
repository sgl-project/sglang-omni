package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"image"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unsafe"

	"golang.org/x/image/draw"
	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

const taskImageBytes = 12 << 20

// Pin explicit writes across the final scan. A directory change alone
// could have come from another program. Never infer a path from prose.
type taskImagePins []*os.File

func pinTaskImages(dir string, root os.FileInfo, steps []harness.Step) taskImagePins {
	var pins taskImagePins
	seen := map[string]bool{}
	for _, step := range steps {
		if !step.Done || step.Failed || step.Denied || (step.Tool != "write" && step.Tool != "edit") {
			continue
		}
		var arg struct {
			Path string `json:"file_path"`
		}
		if json.Unmarshal([]byte(step.Input), &arg) != nil {
			continue
		}
		path, _ := strings.CutPrefix(filepath.ToSlash(arg.Path), filepath.ToSlash(dir)+"/")
		if seen[path] {
			continue
		}
		seen[path] = true
		if f, _ := openTaskImage(dir, path, root); f != nil {
			pins = append(pins, f)
			if len(pins) == taskFilesMax {
				break
			}
		}
	}
	return pins
}

func (pins taskImagePins) close() {
	for _, f := range pins {
		f.Close()
	}
}

func taskImageVersion(f *os.File) int64 {
	var basic struct {
		Creation, Access, Write, Change int64
		Attributes, Padding             uint32
	}
	if windows.GetFileInformationByHandleEx(windows.Handle(f.Fd()), windows.FileBasicInfo, (*byte)(unsafe.Pointer(&basic)), uint32(unsafe.Sizeof(basic))) != nil {
		return 0
	}
	return basic.Change
}

func (pins taskImagePins) changed(dir string, turn time.Time, before *taskFolderScan, now foldersnap.Folder, files []foldersnap.Change) (*taskImageSet, []foldersnap.Change) {
	if len(pins) == 0 {
		return nil, files
	}
	root := before.root
	s := &taskImageSet{dir: dir, turn: turn, read: make(map[string]func() *taskCoverBitmap)}
	for _, file := range pins {
		path := file.Name()
		info, err := file.Stat()
		version := taskImageVersion(file)
		if err != nil || version == 0 || !now.MatchesFile(path, info) || before.files.MatchesFile(path, info) {
			continue
		}
		index := slices.IndexFunc(files, func(c foldersnap.Change) bool { return cmp.Or(c.To, c.Path) == path })
		if index < 0 {
			// Diff summarizes a newly created subtree by its directory.
			if len(files) >= taskFilesMax || !slices.ContainsFunc(files, func(c foldersnap.Change) bool {
				return c.Kind == foldersnap.New && strings.HasPrefix(path, c.Path+"/")
			}) {
				continue
			}
			files = append(files, foldersnap.Change{Path: path, Kind: foldersnap.New})
		} else if index >= taskFilesMax || files[index].Kind == foldersnap.Deleted {
			continue
		}
		s.read[path] = func() *taskCoverBitmap {
			f, current := openTaskImage(dir, path, root)
			if f == nil {
				return nil
			}
			defer f.Close()
			if !os.SameFile(info, current) || version != taskImageVersion(f) || info.Size() != current.Size() || !info.ModTime().Equal(current.ModTime()) {
				return nil
			}
			data, err := io.ReadAll(io.LimitReader(f, taskImageBytes+1))
			if err != nil || int64(len(data)) != info.Size() || version != taskImageVersion(f) {
				return nil
			}
			return decodeTaskImage(path, data)
		}
	}
	return s, files
}

func taskImageName(path string) bool {
	if !fs.ValidPath(path) || !filepath.IsLocal(path) || strings.ContainsAny(path, "\\:*?\"<>|") {
		return false
	}
	for part := range strings.SplitSeq(path, "/") {
		// On some Windows releases the device check accepts NUL.ext.
		base, _, _ := strings.Cut(part, ".")
		base = strings.ToUpper(strings.TrimRight(base, " "))
		switch base {
		case "", "NUL", "AUX", "PRN", "CON", "CONIN$", "CONOUT$", "CLOCK$":
			return false
		}
		if (strings.HasPrefix(base, "COM") || strings.HasPrefix(base, "LPT")) && len([]rune(base)) == 4 &&
			strings.ContainsAny(base[3:], "0123456789¹²³") {
			return false
		}
		if strings.HasPrefix(part, ".") || strings.HasSuffix(part, ".") || strings.HasSuffix(part, " ") ||
			strings.IndexFunc(part, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
			return false
		}
	}
	return true
}

// Open relative to a directory handle. Refuse redirection anywhere in
// the walk, including the selected directory itself and its ancestors.
func taskImageChild(parent windows.Handle, path string, dir bool) *os.File {
	name, err := windows.NewNTUnicodeString(filepath.FromSlash(path))
	if err != nil {
		return nil
	}
	oa := windows.OBJECT_ATTRIBUTES{RootDirectory: parent, ObjectName: name, Attributes: windows.OBJ_DONT_REPARSE}
	oa.Length = uint32(unsafe.Sizeof(oa))
	access, share, kind := uint32(windows.FILE_READ_DATA|windows.FILE_READ_ATTRIBUTES|windows.SYNCHRONIZE), uint32(windows.FILE_SHARE_READ), uint32(windows.FILE_NON_DIRECTORY_FILE)
	if dir {
		access = windows.FILE_TRAVERSE | windows.FILE_READ_ATTRIBUTES | windows.SYNCHRONIZE
		share |= windows.FILE_SHARE_WRITE
		kind = windows.FILE_DIRECTORY_FILE
	}
	var h windows.Handle
	var ios windows.IO_STATUS_BLOCK
	opt := kind | windows.FILE_SYNCHRONOUS_IO_NONALERT | windows.FILE_OPEN_REPARSE_POINT
	if windows.NtCreateFile(&h, access, &oa, &ios, nil, 0, share, windows.FILE_OPEN, opt, 0, 0) != nil {
		return nil
	}
	var info windows.ByHandleFileInformation
	const reject = windows.FILE_ATTRIBUTE_REPARSE_POINT | windows.FILE_ATTRIBUTE_OFFLINE |
		windows.FILE_ATTRIBUTE_RECALL_ON_OPEN | windows.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
	if typ, err := windows.GetFileType(h); err != nil || typ != windows.FILE_TYPE_DISK ||
		windows.GetFileInformationByHandle(h, &info) != nil || info.FileAttributes&reject != 0 || (!dir && info.NumberOfLinks != 1) {
		windows.CloseHandle(h)
		return nil
	}
	return os.NewFile(uintptr(h), path)
}

func openTaskImage(dir, path string, root os.FileInfo) (*os.File, os.FileInfo) {
	if root == nil || !taskDocumentPreview(path) || !taskImageName(path) || !filepath.IsAbs(dir) ||
		len(filepath.VolumeName(dir)) != 2 || len(dir) <= 3 || filepath.Clean(dir) != dir || !taskImageName(filepath.ToSlash(dir[3:])) {
		return nil, nil
	}
	drive, err := windows.UTF16PtrFromString(dir[:3])
	if err != nil || windows.GetDriveType(drive) != windows.DRIVE_FIXED {
		return nil, nil
	}
	h, err := windows.CreateFile(drive, windows.FILE_TRAVERSE, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE,
		nil, windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS|windows.FILE_FLAG_OPEN_REPARSE_POINT, 0)
	if err != nil {
		return nil, nil
	}
	defer windows.CloseHandle(h)
	parent := taskImageChild(h, dir[3:], true)
	if parent == nil {
		return nil, nil
	}
	defer parent.Close()
	if stat, err := parent.Stat(); err != nil || !os.SameFile(root, stat) {
		return nil, nil
	}
	f := taskImageChild(windows.Handle(parent.Fd()), path, false)
	if f == nil {
		return nil, nil
	}
	stat, err := f.Stat()
	if err != nil || !stat.Mode().IsRegular() || stat.Size() <= 0 || stat.Size() > taskImageBytes {
		f.Close()
		return nil, nil
	}
	return f, stat
}

var taskImageDecode sync.Mutex

func decodeTaskImage(path string, data []byte) *taskCoverBitmap {
	if len(data) == 0 || len(data) > taskImageBytes {
		return nil
	}
	var config func(io.Reader) (image.Config, error)
	var decode func(io.Reader) (image.Image, error)
	switch strings.ToLower(filepath.Ext(path)) {
	case ".png":
		config, decode = png.DecodeConfig, png.Decode
	case ".jpg", ".jpeg":
		config, decode = jpeg.DecodeConfig, jpeg.Decode
	case ".gif":
		config, decode = gif.DecodeConfig, gif.Decode // never decode the animation
	default:
		return nil
	}
	c, err := config(bytes.NewReader(data))
	if err != nil || c.Width < 1 || c.Height < 1 || c.Width > 8192 || c.Height > 8192 || c.Width*c.Height > 12_000_000 {
		return nil
	}
	taskImageDecode.Lock()
	defer taskImageDecode.Unlock()
	src, err := decode(bytes.NewReader(data))
	if err != nil || !src.Bounds().In(image.Rect(0, 0, c.Width, c.Height)) || src.Bounds().Empty() {
		return nil
	}
	// The card is 92 x 64 logical units. Keep enough detail for 4x DPI.
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	scale := min(1.0, 368.0/float64(w), 256.0/float64(h))
	dst := image.NewRGBA(image.Rect(0, 0, max(1, int(float64(w)*scale+0.5)), max(1, int(float64(h)*scale+0.5))))
	draw.ApproxBiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Src, nil)
	return newTaskCoverBitmap(dst)
}
