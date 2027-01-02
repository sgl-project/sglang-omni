-- Start and end offsets on the meeting clock, used only when building minutes.
ALTER TABLE meetings ADD COLUMN voice_inputs TEXT NOT NULL DEFAULT '';
