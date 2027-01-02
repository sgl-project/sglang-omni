from gateway.config import Settings


def switches(**chosen):
    settings = Settings.model_validate(chosen)
    return (
        settings.vision_reasoning,
        settings.executor_select_text,
        settings.fresh_verifier,
    )


def test_kimi_k3_gets_the_measured_switches_unless_they_are_set():
    assert switches(vision_model="kimi-k3-2-flash") == ("low", True, True)
    assert switches(
        vision_model="kimi-k3-2-flash",
        vision_reasoning="",
        executor_select_text=False,
        fresh_verifier=False,
    ) == ("", False, False)


def test_other_models_keep_the_switches_off():
    assert switches(vision_model="Qwen/Qwen3.8-27B") == (None, False, False)
