package meeting

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"time"
)

// VoiceModel contains only verified model weights. Each call starts a new
// encoder and builds a new set of voices; no meeting data survives in it.
type VoiceModel struct {
	independentChinese bool
	consent            context.Context
	revoke             context.CancelFunc
	encode             func(context.Context, [][]byte) ([]voiceVector, error)
}

// OpenVoiceModel accepts the same 3D-Speaker export as audio/speaker_embedding.py.
// Pass exactly the bytes checked here, not a path that can change later.
func OpenVoiceModel(helper, path string, independentChinese bool) (*VoiceModel, error) {
	const size = 28281164
	const digest = "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2"
	if _, err := exec.LookPath(helper); err != nil {
		return nil, err
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() != size {
		return nil, errors.New("invalid voice model file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	model := make([]byte, size+1)
	n, err := io.ReadFull(f, model)
	model = model[:n]
	if err != io.ErrUnexpectedEOF || n != size || fmt.Sprintf("%x", sha256.Sum256(model)) != digest {
		return nil, errors.New("unexpected voice model checksum")
	}
	consent, revoke := context.WithCancel(context.Background())
	return &VoiceModel{independentChinese: independentChinese, consent: consent, revoke: revoke, encode: func(ctx context.Context, groups [][]byte) ([]voiceVector, error) {
		return encodeVoices(ctx, helper, model, groups)
	}}, nil
}

// Revoke stops an in-flight encoder as well as any queued use of this model.
func (m *VoiceModel) Revoke() { m.revoke() }

func encodeVoices(ctx context.Context, helper string, model []byte, groups [][]byte) ([]voiceVector, error) {
	readers := []io.Reader{bytes.NewReader(model)}
	for _, pcm := range groups {
		size := binary.LittleEndian.AppendUint32(nil, uint32(len(pcm)/2))
		readers = append(readers, bytes.NewReader(size), bytes.NewReader(pcm))
	}
	cmd := exec.CommandContext(ctx, helper)
	configureVoiceEncoder(cmd)
	cmd.Stdin = io.MultiReader(readers...)
	// A nil Stderr discards diagnostics. Never include audio or vectors in logs.
	var output bytes.Buffer
	cmd.Stdout = &output
	cmd.WaitDelay = time.Second
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	features := make([]voiceVector, len(groups))
	if output.Len() != binary.Size(features) {
		return nil, errors.New("invalid voice encoder output")
	}
	return features, binary.Read(&output, binary.LittleEndian, features)
}
