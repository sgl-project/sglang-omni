package meeting

// WaitCompressForTest waits for the recordings m is compressing.
func WaitCompressForTest(m *Manager) { m.compressing.Wait() }
