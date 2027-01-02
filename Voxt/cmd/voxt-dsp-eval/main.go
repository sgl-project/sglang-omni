package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
)

type output struct {
	SampleRate int                `json:"sampleRate"`
	InBytes    int                `json:"inBytes"`
	OutBytes   int                `json:"outBytes"`
	Report     dsp.AdaptiveReport `json:"report"`
}

func readWAVPCM16(path string) ([]byte, int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	if len(data) < 44 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a RIFF/WAVE file: %s", path)
	}
	sr := 16000
	channels := 1
	bits := 16
	off := 12
	var pcm []byte
	for off+8 <= len(data) {
		id := string(data[off : off+4])
		sz := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		off += 8
		if off+sz > len(data) {
			sz = len(data) - off
		}
		chunk := data[off : off+sz]
		switch id {
		case "fmt ":
			if len(chunk) >= 16 {
				channels = int(binary.LittleEndian.Uint16(chunk[2:4]))
				sr = int(binary.LittleEndian.Uint32(chunk[4:8]))
				bits = int(binary.LittleEndian.Uint16(chunk[14:16]))
			}
		case "data":
			pcm = chunk
		}
		off += sz
		if sz%2 == 1 {
			off++
		}
	}
	if bits != 16 || channels != 1 || len(pcm) == 0 {
		return nil, 0, fmt.Errorf("unsupported WAV (ch=%d bits=%d bytes=%d)", channels, bits, len(pcm))
	}
	return pcm, sr, nil
}

func writeWAVPCM16(path string, pcm []byte, sr int) error {
	buf := make([]byte, 44+len(pcm))
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+len(pcm)))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16)
	binary.LittleEndian.PutUint16(buf[20:22], 1)
	binary.LittleEndian.PutUint16(buf[22:24], 1)
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sr))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(sr*2))
	binary.LittleEndian.PutUint16(buf[32:34], 2)
	binary.LittleEndian.PutUint16(buf[34:36], 16)
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(len(pcm)))
	copy(buf[44:], pcm)
	return os.WriteFile(path, buf, 0o644)
}

func main() {
	inPath := flag.String("in", "", "input 16-bit mono WAV file")
	outPath := flag.String("out", "", "optional cleaned WAV output path")
	profile := flag.String("profile", "", "optional DSP profile (default, no_vpio_close, ambient_meeting)")
	flag.Parse()
	if *inPath == "" {
		fmt.Fprintln(os.Stderr, "missing -in")
		os.Exit(2)
	}
	pcm, sr, err := readWAVPCM16(*inPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	cleaned, rep := dsp.ProcessAdaptiveFile(pcm, sr, dsp.AdaptiveParamsForProfile(*profile))
	if *outPath != "" {
		if err := writeWAVPCM16(*outPath, cleaned, sr); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	enc := json.NewEncoder(os.Stdout)
	_ = enc.Encode(output{
		SampleRate: sr,
		InBytes:    len(pcm),
		OutBytes:   len(cleaned),
		Report:     rep,
	})
}
