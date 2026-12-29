//go:build darwin

package macx

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type audioRef = uintptr

func encodeAAC(ctx context.Context, wav, out string) error {
	msg, err := exec.CommandContext(ctx, "/usr/bin/afconvert", "-f", "m4af", "-d", "aac", "-s", "1", wav, out).CombinedOutput()
	if err != nil {
		if m := strings.TrimSpace(string(msg)); m != "" {
			return fmt.Errorf("afconvert: %w (%s)", err, m)
		}
		return fmt.Errorf("afconvert: %w", err)
	}
	return nil
}

const (
	propFileDataFormat   = 0x66666d74 // 'ffmt'
	propClientDataFormat = 0x63666d74 // 'cfmt'
	propFileLengthFrames = 0x2366726d // '#frm'
	formatLinearPCM      = 0x6c70636d // 'lpcm'
	formatSignedPacked   = 0x4 | 0x8  // kAudioFormatFlagIsSignedInteger | IsPacked
)

type streamFormat struct {
	sampleRate       float64
	formatID         uint32
	formatFlags      uint32
	bytesPerPacket   uint32
	framesPerPacket  uint32
	bytesPerFrame    uint32
	channelsPerFrame uint32
	bitsPerChannel   uint32
	reserved         uint32
}

// bufferList is an AudioBufferList of one buffer.
type bufferList struct {
	count    uint32
	_        uint32
	channels uint32
	size     uint32
	data     unsafe.Pointer
}

var ext struct {
	once        sync.Once
	err         error
	urlFromPath func(alloc uintptr, path *byte, n int, dir bool) uintptr
	release     func(uintptr)
	open        func(url uintptr, ref *uintptr) int32
	getProperty func(ref uintptr, id uint32, size *uint32, out unsafe.Pointer) int32
	setProperty func(ref uintptr, id uint32, size uint32, in unsafe.Pointer) int32
	read        func(ref uintptr, frames *uint32, list *bufferList) int32
	seek        func(ref uintptr, frame int64) int32
	dispose     func(ref uintptr) int32
}

func loadExt() error {
	ext.once.Do(func() {
		const rtld = purego.RTLD_GLOBAL | purego.RTLD_NOW
		cf, err := purego.Dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", rtld)
		if err != nil {
			ext.err = err
			return
		}
		at, err := purego.Dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", rtld)
		if err != nil {
			ext.err = err
			return
		}
		purego.RegisterLibFunc(&ext.urlFromPath, cf, "CFURLCreateFromFileSystemRepresentation")
		purego.RegisterLibFunc(&ext.release, cf, "CFRelease")
		purego.RegisterLibFunc(&ext.open, at, "ExtAudioFileOpenURL")
		purego.RegisterLibFunc(&ext.getProperty, at, "ExtAudioFileGetProperty")
		purego.RegisterLibFunc(&ext.setProperty, at, "ExtAudioFileSetProperty")
		purego.RegisterLibFunc(&ext.read, at, "ExtAudioFileRead")
		purego.RegisterLibFunc(&ext.seek, at, "ExtAudioFileSeek")
		purego.RegisterLibFunc(&ext.dispose, at, "ExtAudioFileDispose")
	})
	return ext.err
}

func statusError(call string, st int32) error {
	return fmt.Errorf("macx: %s: OSStatus %d", call, st)
}

func openAudioFile(path string) (*AudioFile, error) {
	if err := loadExt(); err != nil {
		return nil, err
	}
	b := []byte(path)
	if len(b) == 0 {
		return nil, fmt.Errorf("macx: no audio file path")
	}
	url := ext.urlFromPath(0, &b[0], len(b), false)
	if url == 0 {
		return nil, fmt.Errorf("macx: bad audio file path %q", path)
	}
	var ref uintptr
	st := ext.open(url, &ref)
	ext.release(url)
	if st != 0 {
		return nil, statusError("ExtAudioFileOpenURL", st)
	}
	f := &AudioFile{ref: ref}
	if err := f.configure(); err != nil {
		ext.dispose(ref)
		return nil, err
	}
	return f, nil
}

// configure asks for PCM16 mono at the file's own rate and reads the length.
func (f *AudioFile) configure() error {
	var file streamFormat
	size := uint32(unsafe.Sizeof(file))
	if st := ext.getProperty(f.ref, propFileDataFormat, &size, unsafe.Pointer(&file)); st != 0 {
		return statusError("ExtAudioFileGetProperty(FileDataFormat)", st)
	}
	if !(file.sampleRate >= 1 && file.sampleRate <= 1e6) { // NaN fails too
		return fmt.Errorf("macx: audio file's sample rate %v", file.sampleRate)
	}
	client := streamFormat{
		sampleRate: file.sampleRate, formatID: formatLinearPCM, formatFlags: formatSignedPacked,
		bytesPerPacket: 2, framesPerPacket: 1, bytesPerFrame: 2, channelsPerFrame: 1, bitsPerChannel: 16,
	}
	if st := ext.setProperty(f.ref, propClientDataFormat, uint32(unsafe.Sizeof(client)), unsafe.Pointer(&client)); st != 0 {
		return statusError("ExtAudioFileSetProperty(ClientDataFormat)", st)
	}
	var frames int64
	size = uint32(unsafe.Sizeof(frames))
	if st := ext.getProperty(f.ref, propFileLengthFrames, &size, unsafe.Pointer(&frames)); st != 0 {
		return statusError("ExtAudioFileGetProperty(FileLengthFrames)", st)
	}
	f.rate, f.length = int(file.sampleRate), frames
	return nil
}

// read decodes up to len(s) frames into s; 0 at the end.
func (f *AudioFile) read(s []int16) (int, error) {
	if f.ref == 0 {
		return 0, os.ErrClosed
	}
	if len(s) == 0 {
		return 0, nil
	}
	var pin runtime.Pinner
	pin.Pin(&s[0]) // the list hands the buffer to AudioToolbox
	defer pin.Unpin()
	list := bufferList{count: 1, channels: 1, size: uint32(2 * len(s)), data: unsafe.Pointer(&s[0])}
	frames := uint32(len(s))
	if st := ext.read(f.ref, &frames, &list); st != 0 {
		return 0, statusError("ExtAudioFileRead", st)
	}
	return int(frames), nil
}

func (f *AudioFile) seek(frame int64) error {
	if f.ref == 0 {
		return os.ErrClosed
	}
	if st := ext.seek(f.ref, frame); st != 0 {
		return statusError("ExtAudioFileSeek", st)
	}
	return nil
}

func (f *AudioFile) close() error {
	if f.ref == 0 {
		return nil
	}
	st := ext.dispose(f.ref)
	f.ref = 0
	if st != 0 {
		return statusError("ExtAudioFileDispose", st)
	}
	return nil
}
