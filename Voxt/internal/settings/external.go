package settings

import "reflect"

// ApplyExternal serializes a reviewed, multi-table transaction with Update.
// The callback checks the database version and the exact snapshot inside
// BEGIN IMMEDIATE. The settings cache changes only after SQLite commits.
func (s *Store) ApplyExternal(document string, commit func() error) error {
	next, err := Migrate([]byte(document))
	if err != nil {
		return err
	}
	s.update.Lock()
	old := s.Get()
	if err := commit(); err != nil {
		s.update.Unlock()
		return err
	}
	s.mu.Lock()
	s.cur = next
	s.mu.Unlock()
	s.update.Unlock()
	if s.publish != nil && !reflect.DeepEqual(old, next) {
		s.publish(Changed{Old: old, New: clone(next)})
	}
	return nil
}
