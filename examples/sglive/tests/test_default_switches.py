from gateway.config import Settings


def switches(**chosen):
    settings = Settings.model_validate(
        {"vision_base_url": "https://api.example.com/v1", **chosen}
    )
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


def test_low_reasoning_needs_both_of_the_other_switches():
    assert switches(vision_model="kimi-k3-2-flash", fresh_verifier=False) == (
        None,
        True,
        False,
    )


def test_a_server_of_ones_own_keeps_the_switches_off():
    assert switches(
        vision_model="moonshotai/Kimi-K3",
        vision_base_url="http://127.0.0.1:28903/v1",
    ) == (None, False, False)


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
        hosted = {"executor_base_url": "https://api.example.com/v1"}
        return Settings.model_validate(hosted | chosen).executor_reasoning

    assert effort(executor_model="kimi-k3-2-flash") == "low"
    assert effort(executor_model="kimi-k3-2-flash", executor_reasoning="") == ""
    assert effort(executor_model="kimi-k3-2-flash", desktop=True) is None
    assert effort(executor_model="Qwen/Qwen3.8-27B") is None
    local = "http://127.0.0.1:28903/v1"
    assert effort(executor_model="moonshotai/Kimi-K3", executor_base_url=local) is None
