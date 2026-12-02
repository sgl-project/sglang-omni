-- Video zones of a meeting (internal/meeting/media.go): JSON written only by
-- SetMeetingMedia, so UpdateMeeting never clears it.
ALTER TABLE meetings ADD COLUMN media TEXT NOT NULL DEFAULT '';
