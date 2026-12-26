package main

type featureActions interface {
	keyActions
	navigate(path string)
	// openLabLayer shows a layer of feature's instructions in Lab.
	openLabLayer(feature, layer string)
	setDictionaryASRHints(on bool)
	setSessionsOn(on bool)
	// The models beside the pickers (feature_models.go).
	modelsActions
	openRemoteProvider(kind, id string)
	openFeaturePermissions()
	openFeatureSpeechModels()
	downloadModelPack(id string) // a model and, for the recommended one, its draft
	openFeatureLanguageModels()
	selectFeatureModel(feature, kind, id string)
	setFeatureEnhance(on bool)
	setFeatureCleanup(on bool)
	setFeatureStructure(on bool)
	setFeatureCleanWhen(when string) // a settings.Clean* value
	selectFeatureTarget(code string)
	addFeatureTargetVariable()
	setFeatureEndWord(word string)
}
