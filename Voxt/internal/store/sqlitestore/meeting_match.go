package sqlitestore

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/egoist/mygo/plugins/sqlite"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The plugin batches SQL statements without a transaction callback. Capture
// the decision once, before either DELETE changes the snapshot being checked.
// Live translations can finish during recognition. They are generated from
// the old lines and do not invalidate the new transcript.
const matchSnapshot = `CREATE TEMP TABLE matched_meeting AS
SELECT seq FROM meetings
WHERE seq = ? AND id = ? AND audio = ? AND speakers = ? AND status = ?
AND (SELECT count(*) FROM meeting_segments WHERE meeting_seq = meetings.seq) = ?
AND NOT EXISTS (
  SELECT idx, source, speaker, start_ms, end_ms, text, final
  FROM meeting_segments WHERE meeting_seq = meetings.seq
  EXCEPT
  SELECT value ->> '$.Idx', value ->> '$.Source', value ->> '$.Speaker',
         value ->> '$.StartMS', value ->> '$.EndMS', value ->> '$.Text',
         value ->> '$.Final' FROM json_each(?)
)`

func (r *meetingsRepo) SaveMatchedTracks(ctx context.Context, before store.Meeting, previous []store.MeetingSegment, tracks map[store.SegmentSource]store.MatchedTrack) (bool, error) {
	snapshot, err := json.Marshal(previous)
	if err != nil {
		return false, err
	}
	stmts := []sqlite.Statement{{SQL: matchSnapshot, Args: []any{
		before.Seq, before.ID, before.Audio, before.Speakers, string(before.Status), len(previous), string(snapshot),
	}}}
	next := 0
	for _, row := range previous {
		next = max(next, row.Idx+1)
	}
	for _, src := range segmentSources {
		track, ok := tracks[src]
		if !ok {
			continue
		}
		if track.LiveLabels == nil {
			stmts = append(stmts, sqlite.Statement{SQL: `DELETE FROM meeting_segments
WHERE meeting_seq IN (SELECT seq FROM matched_meeting) AND source = ?`, Args: []any{string(src)}})
		} else {
			for idx, label := range track.LiveLabels {
				stmts = append(stmts, sqlite.Statement{SQL: `UPDATE meeting_segments SET speaker = ?
WHERE meeting_seq IN (SELECT seq FROM matched_meeting) AND source = ? AND idx = ? AND speaker = ''`,
					Args: []any{label, string(src), idx}})
			}
		}
		for _, row := range track.Rows {
			if row.Source != src {
				return false, fmt.Errorf("meeting segment source: %w", core.ErrInvalid)
			}
			stmts = append(stmts, sqlite.Statement{SQL: `INSERT INTO meeting_segments
(meeting_seq, idx, source, speaker, start_ms, end_ms, text, translation, final)
SELECT seq, ?, ?, ?, ?, ?, ?, ?, ? FROM matched_meeting`,
				Args: []any{next, string(src), row.Speaker, row.StartMS, row.EndMS, row.Text, row.Translation, bool01(row.Final)}})
			next++
		}
	}
	finish := len(stmts)
	stmts = append(stmts,
		sqlite.Statement{SQL: `UPDATE meetings SET status = 'done', audio_until = NULL
WHERE seq IN (SELECT seq FROM matched_meeting)`},
		sqlite.Statement{SQL: `DROP TABLE temp.matched_meeting`})
	results, err := r.db.Transaction(ctx, stmts)
	if err != nil {
		return false, wrap("meeting matched tracks", err)
	}
	return results[finish].Changes == 1, nil
}

func (r *meetingsRepo) InterruptMatching(ctx context.Context, before store.Meeting, until time.Time) error {
	// A retry needs the recording. Never extend an existing deletion deadline.
	_, err := r.db.Execute(ctx, `UPDATE meetings SET
status = CASE WHEN audio = '' THEN 'done' ELSE 'interrupted' END,
audio_until = CASE WHEN audio = '' THEN NULL WHEN coalesce(audio_until, 0) = 0 THEN ? ELSE audio_until END
WHERE seq = ? AND id = ? AND status = ? AND status IN ('finishing', 'interrupted') AND (audio = ? OR audio = '')`,
		untilMS(until), before.Seq, before.ID, string(before.Status), before.Audio)
	return wrap("interrupt meeting matching", err)
}

// Unlike SaveMatchedTracks this never finishes a meeting or clears audio_until.
// A late translation can be kept verbatim because no row is replaced.
func (r *meetingsRepo) FillSpeakerLabels(ctx context.Context, before store.Meeting, previous []store.MeetingSegment, labels map[int]string) (bool, error) {
	if before.Status != store.MeetingDone || before.Audio == "" || len(labels) == 0 {
		return false, nil
	}
	snapshot, err := json.Marshal(previous)
	if err != nil {
		return false, err
	}
	rows := make(map[int]store.MeetingSegment, len(previous))
	for _, row := range previous {
		rows[row.Idx] = row
	}
	stmts := []sqlite.Statement{{SQL: matchSnapshot, Args: []any{
		before.Seq, before.ID, before.Audio, before.Speakers, string(before.Status), len(previous), string(snapshot),
	}}}
	for idx, label := range labels {
		row, ok := rows[idx]
		if !ok || row.Source != store.SegmentSystem || !row.Final || row.Speaker != "" || label == "" {
			return false, core.ErrInvalid
		}
		stmts = append(stmts, sqlite.Statement{SQL: `UPDATE meeting_segments SET speaker = ?
WHERE meeting_seq IN (SELECT seq FROM matched_meeting) AND source = ? AND idx = ? AND speaker = ''`, Args: []any{label, string(store.SegmentSystem), idx}})
	}
	stmts = append(stmts, sqlite.Statement{SQL: "DROP TABLE temp.matched_meeting"})
	results, err := r.db.Transaction(ctx, stmts)
	if err != nil {
		return false, wrap("fill meeting speaker labels", err)
	}
	return results[1].Changes == 1, nil
}
