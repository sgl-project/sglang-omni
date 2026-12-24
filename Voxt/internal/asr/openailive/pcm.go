package openailive

import "encoding/binary"

// converter interpolates 16 kHz mono PCM16LE at 24 kHz. Keep the last
// sample and any half sample across Send calls. In thirds of an input
// sample, advance by two for each output and three for each input.
type converter struct {
	low          byte
	odd, started bool
	prev, phase  int32
}

func (c *converter) convert(pcm []byte, finish bool) []byte {
	out := make([]byte, 0, len(pcm)*3/2+6)
	for _, b := range pcm {
		if !c.odd {
			c.low, c.odd = b, true
			continue
		}
		c.odd = false
		next := int32(int16(uint16(c.low) | uint16(b)<<8))
		if !c.started {
			c.started, c.prev = true, next
			continue
		}
		for c.phase < 3 {
			value := (c.prev*(3-c.phase) + next*c.phase) / 3
			out = binary.LittleEndian.AppendUint16(out, uint16(value))
			c.phase += 2
		}
		c.phase -= 3
		c.prev = next
	}
	// Hold the last sample to the end of the recording.
	if finish && c.started {
		for c.phase < 3 {
			out = binary.LittleEndian.AppendUint16(out, uint16(c.prev))
			c.phase += 2
		}
	}
	return out
}
