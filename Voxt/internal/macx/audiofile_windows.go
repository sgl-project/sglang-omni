package macx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

type audioRef struct {
	requests chan func(*mediaStream) error
	reply    chan error
}

type mediaStream struct {
	source  *mediaSource
	pending []int16
	trimTo  int64
}

func localMediaPath(path string) (string, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !st.Mode().IsRegular() {
		return "", errors.New("expected an audio or video file")
	}
	return path, nil
}

func openAudioFile(path string) (*AudioFile, error) {
	path, err := localMediaPath(path)
	if err != nil {
		return nil, err
	}
	requests := make(chan func(*mediaStream) error)
	reply := make(chan error)
	f := &AudioFile{ref: audioRef{requests, reply}}
	go func() {
		reply <- withMedia(func() error {
			src, err := openMediaSource(path, 16000)
			if err != nil {
				// Some codecs only expose their native rate. Downmix in the
				// reader and let the transcriber resample to its own rate.
				src, err = openMediaSource(path, 0)
				if err != nil {
					return err
				}
			}
			defer src.close()
			f.rate = int(src.rate)
			if src.ticks > 0 && src.ticks < 1<<61/int64(src.rate) {
				f.length = (src.ticks*int64(src.rate) + mfTicks/2) / mfTicks
			}
			reply <- nil
			stream := mediaStream{source: src, trimTo: -1}
			for fn := range requests {
				reply <- fn(&stream)
			}
			return nil
		})
	}()
	if err = <-reply; err != nil {
		return nil, err
	}
	return f, nil
}

func (s *mediaStream) load() error {
	src := s.source
	sample, at, err := src.next()
	if err != nil || sample == nil {
		return err
	}
	defer sample.release()
	var buf *mfObject
	if err = sample.call(mfContiguous, uintptr(unsafe.Pointer(&buf))); err != nil {
		return err
	}
	defer buf.release()
	var data *byte
	var size uint32
	if err = buf.call(mfLock, uintptr(unsafe.Pointer(&data)), 0, uintptr(unsafe.Pointer(&size))); err != nil {
		return err
	}
	defer buf.call(mfUnlock)
	bytes := int(src.bits / 8)
	stride := int(src.channels) * bytes
	if size > 64<<20 || int(size)%stride != 0 || data == nil && size != 0 {
		return fmt.Errorf("invalid media buffer size %d", size)
	}
	raw := unsafe.Slice(data, int(size))
	// Discard samples before the requested seek position. The source
	// reader may have started at an earlier AAC packet boundary.
	if s.trimTo >= 0 {
		if at < s.trimTo {
			drop := min((s.trimTo-at)*int64(src.rate)/mfTicks, int64(len(raw)/stride))
			raw = raw[int(drop)*stride:]
		}
		if len(raw) > 0 {
			s.trimTo = -1
		}
	}
	for len(raw) >= stride {
		total := 0
		for offset := bytes - 2; offset < stride; offset += bytes {
			total += int(int16(binary.LittleEndian.Uint16(raw[offset:])))
		}
		s.pending = append(s.pending, int16(total/int(src.channels)))
		raw = raw[stride:]
	}
	return nil
}

func (f *AudioFile) read(out []int16) (int, error) {
	if f.ref.requests == nil {
		return 0, os.ErrClosed
	}
	n := 0
	f.ref.requests <- func(s *mediaStream) error {
		for n < len(out) {
			if len(s.pending) == 0 {
				if s.source.end {
					break
				}
				if err := s.load(); err != nil {
					return err
				}
				if len(s.pending) == 0 {
					continue
				}
			}
			take := copy(out[n:], s.pending)
			n += take
			s.pending = s.pending[take:]
		}
		return nil
	}
	err := <-f.ref.reply
	return n, err
}

func (f *AudioFile) seek(frame int64) error {
	if f.ref.requests == nil {
		return os.ErrClosed
	}
	if frame < 0 || frame > 1<<62/mfTicks {
		return errors.New("invalid audio position")
	}
	f.ref.requests <- func(s *mediaStream) error {
		var units windows.GUID
		target := mfVariant{kind: 20, value: (frame*mfTicks + int64(f.rate)/2) / int64(f.rate)}
		if err := s.source.reader.call(mfSeek, uintptr(unsafe.Pointer(&units)), uintptr(unsafe.Pointer(&target))); err != nil {
			return err
		}
		s.pending = nil
		s.trimTo = target.value
		s.source.end = false
		return nil
	}
	return <-f.ref.reply
}

func (f *AudioFile) close() error {
	if f.ref.requests == nil {
		return nil
	}
	close(f.ref.requests)
	err := <-f.ref.reply
	f.ref = audioRef{}
	return err
}
