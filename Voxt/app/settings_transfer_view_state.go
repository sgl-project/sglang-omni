package main

// Storage hosts opt into the transfer panel by implementing these actions.
// File access, secrets and conflict handling stay in the controller.
type settingsTransferActions interface {
	manageTransfer(settingsTransferIntent)
}

// Passwords belong only to the input control and one deferred action.
// They are never serialized as view state or recorded by the demo.
type settingsTransferIntent struct {
	Op, Key, Value, Password string
}

type transferToggleView struct {
	Key, Title string
	Checked    bool
}

type transferChangeView struct {
	Key, Title, Status, Note, Current, Incoming, Endpoint string
	Choice                                                string
	Conflict, Approve                                     bool
	Unmapped                                              []string
}

type settingsTransferViewState struct {
	RetryStop                                                                 bool
	Expanded, Busy, Enabled, Warning, Review, CanApply, IsSync, NeedsPassword bool
	LegacyImport                                                              bool
	Status, Folder, Mode, Device, Last, Summary, Source, Page, Confirm        string
	Sections, Devices                                                         []transferToggleView
	History                                                                   []transferToggleView
	Changes                                                                   []transferChangeView
	Modes, Profiles, Apps                                                     []string
	Profile                                                                   string
	Shared                                                                    string
	Bulk                                                                      bool
	Previous, Next                                                            bool
	Selected                                                                  bool
}
