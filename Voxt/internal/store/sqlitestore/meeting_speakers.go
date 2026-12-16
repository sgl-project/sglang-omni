package sqlitestore

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
)

func (r *meetingsRepo) RenameSpeakers(ctx context.Context, id string, names map[string]string) error {
	if err := validID(id); err != nil {
		return err
	}
	// An explicit blank must win over a name in a pending end-of-recording save.
	data, err := json.Marshal(names)
	if err != nil {
		return err
	}
	res, err := r.db.Execute(ctx, `UPDATE meetings SET speakers = json_patch(speakers, ?) WHERE id = ?`, string(data), id)
	if err != nil {
		return wrap("meeting speakers", err)
	}
	if res.Changes == 0 {
		return fmt.Errorf("meeting %s: %w", id, core.ErrNotFound)
	}
	return nil
}

// UpdateSegmentSpeakers attaches late audio labels without replacing words,
// translations, ordering or timing. A concurrent first insert can be absent;
// commitSegment rechecks the latest label immediately after that insert.
func (r *meetingsRepo) UpdateSegmentSpeakers(ctx context.Context, seq int64, labels map[int]string) error {
	if seq <= 0 {
		return fmt.Errorf("meeting seq: %w", core.ErrInvalid)
	}
	stmts := make([]sqlite.Statement, 0, len(labels))
	for idx, id := range labels {
		if idx < 0 {
			return fmt.Errorf("meeting segment: %w", core.ErrInvalid)
		}
		stmts = append(stmts, sqlite.Statement{SQL: `UPDATE meeting_segments SET speaker = ? WHERE meeting_seq = ? AND idx = ?`, Args: []any{id, seq, idx}})
	}
	if len(stmts) == 0 {
		return nil
	}
	_, err := r.db.Transaction(ctx, stmts)
	return wrap("meeting speaker labels", err)
}
