package snippet

// TriggerKey returns the exact comparison key used by Check. Importers use it
// to detect an existing trigger without comparing every pair of snippets.
func TriggerKey(trigger string) string { return string(normalize(trigger)) }
