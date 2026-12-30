package openai

import (
	"encoding/binary"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func (s *realtimeStream) trackItemLocked(id string) {
	if id == "" {
		return
	}
	if s.seenItem == nil {
		s.seenItem = make(map[string]bool)
	}
	if !s.seenItem[id] {
		s.seenItem[id] = true
		s.itemOrder = append(s.itemOrder, id)
	}
}

func (s *realtimeStream) allItemsCompletedLocked() bool {
	for _, id := range s.itemOrder {
		if _, ok := s.completed[id]; !ok {
			return false
		}
	}
	return true
}

func (s *realtimeStream) joinedLocked() string {
	var parts []string
	for _, id := range s.itemOrder {
		if t, ok := s.completed[id]; ok {
			if t = strings.TrimSpace(t); t != "" {
				parts = append(parts, t)
			}
		} else if d := strings.TrimSpace(s.deltas[id]); d != "" {
			parts = append(parts, d)
		}
	}
	return joinSegments(parts)
}

// completedPrefixLocked joins only the leading contiguous completed items so EventPiece
// remains a stable prefix of EventFinal even when items complete out of order.
func (s *realtimeStream) completedPrefixLocked() string {
	var parts []string
	for _, id := range s.itemOrder {
		t, ok := s.completed[id]
		if !ok {
			break
		}
		if t = strings.TrimSpace(t); t != "" {
			parts = append(parts, t)
		}
	}
	return joinSegments(parts)
}

func joinSegments(parts []string) string {
	if len(parts) == 0 {
		return ""
	}
	var b strings.Builder
	for i, p := range parts {
		if i > 0 {
			prev := []rune(parts[i-1])
			cur := []rune(p)
			if len(prev) > 0 && len(cur) > 0 && needsSpaceBetween(prev[len(prev)-1], cur[0]) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(p)
	}
	return b.String()
}

func needsSpaceBetween(a, b rune) bool {
	if a == ' ' || b == ' ' || a == '\n' || b == '\n' {
		return false
	}
	isCJK := func(r rune) bool {
		return (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0x3000 && r <= 0x303F) || (r >= 0xFF00 && r <= 0xFFEF)
	}
	return !isCJK(a) || !isCJK(b)
}

// resamplePCM16 linearly resamples mono 16-bit little-endian PCM from inRate to outRate.
func resamplePCM16(pcm []byte, inRate, outRate int) []byte {
	nIn := len(pcm) / 2
	if nIn == 0 {
		return nil
	}
	if inRate <= 0 || outRate <= 0 || inRate == outRate {
		out := make([]byte, nIn*2)
		copy(out, pcm[:nIn*2])
		return out
	}
	nOut := int(int64(nIn) * int64(outRate) / int64(inRate))
	if nOut <= 0 {
		return nil
	}
	out := make([]byte, nOut*2)
	step := float64(inRate) / float64(outRate)
	for i := 0; i < nOut; i++ {
		pos := float64(i) * step
		idx := int(pos)
		frac := pos - float64(idx)
		s0 := float64(int16(binary.LittleEndian.Uint16(pcm[idx*2:])))
		s1 := s0
		if idx+1 < nIn {
			s1 = float64(int16(binary.LittleEndian.Uint16(pcm[(idx+1)*2:])))
		}
		val := s0 + (s1-s0)*frac
		if val > 32767 {
			val = 32767
		} else if val < -32768 {
			val = -32768
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(val)))
	}
	return out
}

// Keep empty turns alongside metered ones so partial charges stay visible.
// If none were metered, the caller can price the recording by duration.
func (s *realtimeStream) transcriptionUsageLocked() asr.Usage {
	var usage asr.Usage
	metered := false
	for _, id := range s.itemOrder {
		part := s.usageByItem[id]
		metered = metered || part.InputDetails.Audio > 0 || part.Seconds > 0 || part.ReportedUSD != nil
		usage.Parts = append(usage.Parts, part)
	}
	if !metered {
		return asr.Usage{}
	}
	return usage
}
