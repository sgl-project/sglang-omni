package main

type modelActionKind string

const (
	modelActionCancel   modelActionKind = "cancel"
	modelActionDelete   modelActionKind = "delete"
	modelActionDiscard  modelActionKind = "discard"
	modelActionUse      modelActionKind = "use"
	modelActionAssign   modelActionKind = "assign"
	modelActionDownload modelActionKind = "download"
)

type modelsActions interface {
	saveNetwork() bool
	closeNetwork()
	downloadModel(id string)
	cancelModel(id string)
	askDeleteModel(id string)
	discardModelDownload(id string)
	useModel(id string)
	confirmModelDelete(id string, allApps bool)
	setModelsKeepLoaded(value string)
	setModelsKeepResident(on bool)
	openModelAssignment(kind, id string)
	applyModelAssignment()
}
