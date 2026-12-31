package macx

// Windows Media Foundation bindings for local files. The method numbers
// follow the Win32 SDK IMFSourceReader, IMFSample, IMFMediaBuffer,
// IMFAttributes and IMFSinkWriter vtables. No codec service or external tool.

import (
	"errors"
	"fmt"
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	mfPlatform   = windows.NewLazySystemDLL("mfplat.dll")
	mfReadWrite  = windows.NewLazySystemDLL("mfreadwrite.dll")
	mfStartup    = mfPlatform.NewProc("MFStartup")
	mfShutdown   = mfPlatform.NewProc("MFShutdown")
	mfCreateType = mfPlatform.NewProc("MFCreateMediaType")
	mfOpenSource = mfReadWrite.NewProc("MFCreateSourceReaderFromURL")
	mfOpenSink   = mfReadWrite.NewProc("MFCreateSinkWriterFromURL")

	mediaMajor     = mediaGUID("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
	mediaSubtype   = mediaGUID("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
	mediaAudio     = mediaGUID("73647561-0000-0010-8000-00aa00389b71")
	mediaPCM       = mediaGUID("00000001-0000-0010-8000-00aa00389b71")
	mediaAAC       = mediaGUID("00001610-0000-0010-8000-00aa00389b71")
	mediaChannels  = mediaGUID("37e48bf5-645e-4c5b-89de-ada9e29b696a")
	mediaRate      = mediaGUID("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
	mediaBits      = mediaGUID("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")
	mediaAlignment = mediaGUID("322de230-9eeb-43bd-ab7a-ff412251541d")
	mediaBytes     = mediaGUID("1aab75c8-cfef-451c-ab95-ac034b8e1731")
	mediaDuration  = mediaGUID("6c990d33-bb8e-477a-8598-0d5d96fcd88a")
)

func mediaGUID(text string) windows.GUID {
	key, err := windows.GUIDFromString("{" + text + "}")
	if err != nil {
		panic(err)
	}
	return key
}

const (
	mfAllStreams  = 0xfffffffe
	mfAudioStream = 0xfffffffd
	mfSource      = 0xffffffff
	mfTicks       = 10_000_000
	mfGetUint     = 7
	mfSetUint     = 21
	mfSetGUID     = 24
	mfSelect      = 4
	mfCurrentType = 6
	mfSetType     = 7
	mfSeek        = 8
	mfRead        = 9
	mfAttribute   = 12
	mfContiguous  = 41
	mfLock        = 3
	mfUnlock      = 4
)

type mfObject struct{ vt *[48]uintptr }

//go:uintptrescapes
func (o *mfObject) call(index int, args ...uintptr) error {
	if o == nil {
		return errors.New("media object not available")
	}
	values := append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)
	hr, _, _ := syscall.SyscallN(o.vt[index], values...)
	runtime.KeepAlive(o)
	if int32(hr) < 0 {
		return fmt.Errorf("Media Foundation method %d: HRESULT 0x%08x", index, uint32(hr))
	}
	return nil
}

func (o *mfObject) release() {
	if o != nil {
		_ = o.call(2)
	}
}

//go:uintptrescapes
func mfInvoke(proc *windows.LazyProc, args ...uintptr) error {
	if err := proc.Find(); err != nil {
		return errors.Join(ErrNoAudioFile, err)
	}
	hr, _, _ := proc.Call(args...)
	if int32(hr) < 0 {
		return fmt.Errorf("%s: HRESULT 0x%08x", proc.Name, uint32(hr))
	}
	return nil
}

// Every decoder or encoder keeps COM initialization, synchronous reads
// and cleanup on one dedicated MTA thread. Playback may call from any thread.
func withMedia(fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := windows.CoInitializeEx(0, windows.COINIT_MULTITHREADED); err != nil && !errors.Is(err, syscall.Errno(1)) {
		return err
	}
	defer windows.CoUninitialize()
	if err := mfInvoke(mfStartup, 0x20070, 1); err != nil {
		return err
	} // MFSTARTUP_NOSOCKET
	defer mfInvoke(mfShutdown)
	return fn()
}

func mfAudioType(rate int, encode bool) (*mfObject, error) {
	var t *mfObject
	if err := mfInvoke(mfCreateType, uintptr(unsafe.Pointer(&t))); err != nil {
		return nil, err
	}
	sub := &mediaPCM
	if encode {
		sub = &mediaAAC
	}
	for key, value := range map[*windows.GUID]*windows.GUID{&mediaMajor: &mediaAudio, &mediaSubtype: sub} {
		if err := t.call(mfSetGUID, uintptr(unsafe.Pointer(key)), uintptr(unsafe.Pointer(value))); err != nil {
			t.release()
			return nil, err
		}
	}
	if rate > 0 {
		attrs := map[*windows.GUID]int{&mediaChannels: 1, &mediaRate: rate, &mediaBits: 16}
		if encode {
			attrs[&mediaBytes] = 12000
		} else {
			attrs[&mediaBytes] = rate * 2
			attrs[&mediaAlignment] = 2
		}
		for key, val := range attrs {
			if err := t.call(mfSetUint, uintptr(unsafe.Pointer(key)), uintptr(val)); err != nil {
				t.release()
				return nil, err
			}
		}
	}
	return t, nil
}

type mediaSource struct {
	reader, format       *mfObject
	rate, channels, bits uint32
	ticks                int64
	end                  bool
}

func (s *mediaSource) close() {
	s.format.release()
	s.reader.release()
}

type mfVariant struct {
	kind     uint16
	reserved [3]uint16
	value    int64
	extra    uintptr
}

func openMediaSource(path string, rate int) (*mediaSource, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	s := &mediaSource{}
	if err = mfInvoke(mfOpenSource, uintptr(unsafe.Pointer(name)), 0, uintptr(unsafe.Pointer(&s.reader))); err != nil {
		return nil, err
	}
	if err = s.selectAudio(rate); err != nil {
		s.close()
		return nil, err
	}
	var duration mfVariant
	if err = s.reader.call(mfAttribute, mfSource, uintptr(unsafe.Pointer(&mediaDuration)), uintptr(unsafe.Pointer(&duration))); err == nil && duration.kind == 21 && duration.value > 0 {
		s.ticks = duration.value
	}
	return s, nil
}

func (s *mediaSource) selectAudio(rate int) error {
	if err := s.reader.call(mfSelect, mfAllStreams, 0); err != nil {
		return err
	}
	if err := s.reader.call(mfSelect, mfAudioStream, 1); err != nil {
		return err
	}
	partial, err := mfAudioType(rate, false)
	if err != nil {
		return err
	}
	defer partial.release()
	if err = s.reader.call(mfSetType, mfAudioStream, 0, uintptr(unsafe.Pointer(partial))); err != nil {
		return err
	}
	if err = s.reader.call(mfCurrentType, mfAudioStream, uintptr(unsafe.Pointer(&s.format))); err != nil {
		return err
	}
	for key, value := range map[*windows.GUID]*uint32{&mediaChannels: &s.channels, &mediaRate: &s.rate, &mediaBits: &s.bits} {
		if err = s.format.call(mfGetUint, uintptr(unsafe.Pointer(key)), uintptr(unsafe.Pointer(value))); err != nil {
			return err
		}
	}
	if s.rate < 1000 || s.rate > 384000 || s.channels < 1 || s.channels > 32 || (s.bits != 16 && s.bits != 24 && s.bits != 32) {
		return fmt.Errorf("unsupported PCM: %d Hz, %d channels, %d bits", s.rate, s.channels, s.bits)
	}
	if rate > 0 && (int(s.rate) != rate || s.channels != 1 || s.bits != 16) {
		return fmt.Errorf("could not negotiate mono PCM16 at %d Hz", rate)
	}
	return nil
}

// The caller owns each returned sample, including a last one marked EOS.
func (s *mediaSource) next() (*mfObject, int64, error) {
	const failed = 1
	const eof = 2
	const changed = 0x20
	for skipped := 0; skipped < 1024; skipped++ {
		if s.end {
			return nil, 0, nil
		}
		var flags uint32
		var sample *mfObject
		var at int64
		err := s.reader.call(mfRead, mfAudioStream, 0, 0, uintptr(unsafe.Pointer(&flags)), uintptr(unsafe.Pointer(&at)), uintptr(unsafe.Pointer(&sample)))
		if err != nil {
			return nil, 0, err
		}
		if flags&(failed|changed) != 0 {
			sample.release()
			return nil, 0, fmt.Errorf("audio stream failed or changed format (flags %#x)", flags)
		}
		s.end = flags&eof != 0
		if sample != nil {
			return sample, at, nil
		}
	}
	return nil, 0, errors.New("audio stream returned no data")
}
