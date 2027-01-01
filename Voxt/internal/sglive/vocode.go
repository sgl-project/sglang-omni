package sglive

// VocodeRequest crosses only the private pipes of the bundled gateway.
// Numbers belong to one bar process, never to a Harness session or a file.
type VocodeRequest struct {
	Tool   string `json:"tool"`
	Number int    `json:"number"`
	Text   string `json:"text"`
}

// VocodeNotice goes straight to the local bar, outside model history.
func (r *Run) VocodeNotice(message string) {
	r.send(map[string]string{"vocode_notice": message})
}
