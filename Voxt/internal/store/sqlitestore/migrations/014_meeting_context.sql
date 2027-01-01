-- VoxtNew database, migration 14: the context the user writes for one
-- meeting (topic, names, terms), before it or after.
ALTER TABLE meetings ADD COLUMN context TEXT NOT NULL DEFAULT '';
