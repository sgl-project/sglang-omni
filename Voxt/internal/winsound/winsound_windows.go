package winsound

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	winmm                = windows.NewLazySystemDLL("winmm.dll")
	procWaveOutOpen      = winmm.NewProc("waveOutOpen")
	procWaveOutPrepare   = winmm.NewProc("waveOutPrepareHeader")
	procWaveOutWrite     = winmm.NewProc("waveOutWrite")
	procWaveOutReset     = winmm.NewProc("waveOutReset")
	procWaveOutUnprepare = winmm.NewProc("waveOutUnprepareHeader")
	procWaveOutClose     = winmm.NewProc("waveOutClose")
)

const (
	waveMapper     = 0xffffffff // WAVE_MAPPER: the default output
	callbackEvent  = 0x50000    // CALLBACK_EVENT
	waveFormatPCM  = 1          // WAVE_FORMAT_PCM
	waveHeaderDone = 1          // WHDR_DONE
	mmBadDeviceID  = 2          // MMSYSERR_BADDEVICEID
	mmNoDriver     = 6          // MMSYSERR_NODRIVER
)

// waveFormat is WAVEFORMATEX.
type waveFormat struct {
	formatTag      uint16
	channels       uint16
	samplesPerSec  uint32
	avgBytesPerSec uint32
	blockAlign     uint16
	bitsPerSample  uint16
	size           uint16
}

// waveHeader is WAVEHDR.
type waveHeader struct {
	data          *byte
	bufferLength  uint32
	bytesRecorded uint32
	user          uintptr
	flags         uint32
	loops         uint32
	next          uintptr
	reserved      uintptr
}

// Voice is a sound that plays.
type Voice struct {
	device windows.Handle
	event  windows.Handle
	header *waveHeader
	pinner runtime.Pinner
	data   []byte

	mu     sync.Mutex
	closed bool
	done   chan struct{}
}

// Play starts left and right (−1…1, at rate Hz) at volume (0–1) on the
// default output and returns at once.
func Play(left, right []float32, rate int, volume float64) (*Voice, error) {
	data, err := interleave(left, right, volume)
	if err != nil {
		return nil, err
	}
	if rate <= 0 {
		return nil, fmt.Errorf("winsound: rate %d", rate)
	}
	event, err := windows.CreateEvent(nil, 0, 0, nil)
	if err != nil {
		return nil, fmt.Errorf("winsound: %w", err)
	}
	format := waveFormat{
		formatTag: waveFormatPCM, channels: 2, samplesPerSec: uint32(rate),
		avgBytesPerSec: uint32(rate) * 4, blockAlign: 4, bitsPerSample: 16,
	}
	v := &Voice{event: event, data: data, done: make(chan struct{})}
	if r, _, _ := procWaveOutOpen.Call(uintptr(unsafe.Pointer(&v.device)), waveMapper,
		uintptr(unsafe.Pointer(&format)), uintptr(event), 0, callbackEvent); r != 0 {
		windows.CloseHandle(event)
		if r == mmBadDeviceID || r == mmNoDriver {
			return nil, ErrNoDevice
		}
		return nil, fmt.Errorf("winsound: waveOutOpen: MMRESULT %d", r)
	}
	// waveOut holds the header and the samples until the sound is done.
	v.header = &waveHeader{data: &data[0], bufferLength: uint32(len(data))}
	v.pinner.Pin(v.header)
	v.pinner.Pin(&data[0])
	size := unsafe.Sizeof(*v.header)
	if r, _, _ := procWaveOutPrepare.Call(uintptr(v.device), uintptr(unsafe.Pointer(v.header)), size); r != 0 {
		v.release(false)
		return nil, fmt.Errorf("winsound: waveOutPrepareHeader: MMRESULT %d", r)
	}
	if r, _, _ := procWaveOutWrite.Call(uintptr(v.device), uintptr(unsafe.Pointer(v.header)), size); r != 0 {
		v.release(true)
		return nil, fmt.Errorf("winsound: waveOutWrite: MMRESULT %d", r)
	}
	go v.wait()
	return v, nil
}

// wait closes the device once the sound is done (played or stopped).
func (v *Voice) wait() {
	for {
		if _, err := windows.WaitForSingleObject(v.event, windows.INFINITE); err != nil {
			break
		}
		if v.isDone() {
			break
		}
	}
	v.release(true)
}

// isDone reads the flag waveOut sets when it gives the header back.
func (v *Voice) isDone() bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.header.flags&waveHeaderDone != 0
}

// release unprepares the header (when prepared), closes the device and
// the event, and unpins the memory. Once.
func (v *Voice) release(prepared bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return
	}
	v.closed = true
	procWaveOutReset.Call(uintptr(v.device))
	if prepared {
		procWaveOutUnprepare.Call(uintptr(v.device), uintptr(unsafe.Pointer(v.header)), unsafe.Sizeof(*v.header))
	}
	procWaveOutClose.Call(uintptr(v.device))
	windows.CloseHandle(v.event)
	v.pinner.Unpin()
	close(v.done)
}

// Stop ends the sound now; one that ended is left alone.
func (v *Voice) Stop() {
	v.mu.Lock()
	defer v.mu.Unlock()
	if !v.closed {
		procWaveOutReset.Call(uintptr(v.device)) // the header comes back done: wait releases it
	}
}

// Done is closed once the sound has ended and its device is closed.
func (v *Voice) Done() <-chan struct{} { return v.done }
