"""Repro (CPU, no model): a delegation the Thinker finishes after response.cancel never becomes a tool call.

Run from the repository root:
    CUDA_VISIBLE_DEVICES= python llada3_live_repro/repro_delegation_after_cancel.py
SpeechSession.step returns early while muted (speech.py:231-233), before the delegation branch
(speech.py:282-301). The official runtime (sglang/src/duplex_live/server.py:497-499) dispatches every
delegation of a chunk after speak(), whether or not the reply is muted.
"""
from sglang_omni.models.llada3_live.speech import SpeechSession


def decision(state, text="", tasks=(), started=False, eos=False):
    return dict(state=state, text=text, text_token_ids=[], attributes=[], raw="", token_ids=[], turn_eos=eos,
                chunk_eos=False, protocol_errors=[], delegation_started=started, delegations=list(tasks))


for cancel in (False, True):
    session = SpeechSession(lambda stream, language, instruct: iter(()))
    events = []
    session.emit = events.append
    session.fail = events.append
    session.step(decision("response", "好的，"), True, 0, "r0")
    if cancel:
        session.interrupt(mute=True)  # what SpeechHooks.control does for response.cancel
    session.step(decision("response", "我帮你查", started=True), False, 1, "r1")
    session.step(decision("response", "", tasks=["查询杭州明天的天气"], eos=True), False, 2, "r2")
    calls = [e.payload["calls"] for e in events if e.modality == "tool"]
    print("with response.cancel" if cancel else "without cancel", "-> tool calls:", calls)
    session.interrupt(closing=True)
