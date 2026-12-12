//go:build !darwin && !linux

package macx

func procMemory(int) (ProcMemory, error) { return ProcMemory{}, ErrUnsupported }

func readSystemMemory() (SystemMemory, error) { return SystemMemory{}, ErrUnsupported }
