//go:build linux && cuda

package models

func init() {
	for i := range catalog {
		switch catalog[i].ID {
		case ASRAccurate:
			catalog[i].Name = "Qwen3-ASR 1.7B (CUDA FP16)"
			catalog[i].Quant = "fp16"
			catalog[i].Repo = "Qwen/Qwen3-ASR-1.7B"
			catalog[i].Revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"
			catalog[i].Files = []File{
				{"chat_template.json", 1161, "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", false},
				{"config.json", 6194, "2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f", false},
				{"generation_config.json", 142, "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", false},
				{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
				{"model-00001-of-00002.safetensors", 4220320824, "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6", true},
				{"model-00002-of-00002.safetensors", 478200688, "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc", true},
				{"model.safetensors.index.json", 64821, "f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60", false},
				{"preprocessor_config.json", 330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", false},
				{"tokenizer_config.json", 12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", false},
				{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
			}
		case ASRFast:
			catalog[i].Name = "Qwen3-ASR 0.6B (CUDA FP16)"
			catalog[i].Quant = "fp16"
			catalog[i].Repo = "Qwen/Qwen3-ASR-0.6B"
			catalog[i].Revision = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
			catalog[i].Files = []File{
				{"chat_template.json", 1161, "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", false},
				{"config.json", 6193, "76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c", false},
				{"generation_config.json", 142, "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", false},
				{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
				{"model.safetensors", 1876091704, "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea", true},
				{"preprocessor_config.json", 330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", false},
				{"tokenizer_config.json", 12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", false},
				{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
			}
		}
	}
}
