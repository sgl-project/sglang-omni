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


def test_the_desktop_and_other_styles_keep_the_switches_off():
    for chosen in (
        {"desktop": True},
        {"client_screen": True},
        {"executor_style": "tools"},
    ):
        assert switches(vision_model="kimi-k3-2-flash", **chosen) == (
            None,
            False,
            False,
        )


def test_a_kimi_k3_router_thinks_at_low_unless_it_is_set():
    def effort(**chosen):
        return Settings.model_validate(chosen).executor_reasoning

    assert effort(executor_model="kimi-k3-2-flash") == "low"
    assert effort(executor_model="kimi-k3-2-flash", executor_reasoning="") == ""
    assert effort(executor_model="kimi-k3-2-flash", desktop=True) is None
    assert effort(executor_model="Qwen/Qwen3.8-27B") is None
