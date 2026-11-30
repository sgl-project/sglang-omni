-- Remember whether Rewrite's instruction came from recognition, including when typed text followed an empty result.
ALTER TABLE history ADD COLUMN spoken_instruction INTEGER NOT NULL DEFAULT 0;
