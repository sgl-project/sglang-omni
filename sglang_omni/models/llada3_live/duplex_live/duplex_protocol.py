"""LLaDA-Live's speech blocks, streaming delegation tags and paralanguage markers."""

ATTRIBUTES = [
    "喜悦",
    "悲伤",
    "生气",
    "愤怒",
    "懊悔",
    "安慰",
    "委屈",
    "撒娇",
    "恐惧",
    "语速快",
    "语速慢",
    "语调高",
    "语调低",
    "音量大",
    "音量小",
    "四川话",
    "粤语",
    "上海话",
    "湖南话",
    "山东话",
    "东北话",
    "陕西话",
    "河北话",
    "安徽话",
    "闽南语",
]


STATES = ("silence", "response", "backchannel", "listen")
# One state, five optional style tags, five body tokens, turn_eos and im_end.
MAX_DUPLEX_TOKENS = 1 + 5 + 5 + 2
AUDIO_TOKENS_PER_CHUNK = 5
# The tokens that frame messages and audio; a message's own text may not contain them.
BOUNDARY_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
)


class DelegationStream:
    """Keep incomplete task text private until its closing token arrives."""

    def __init__(self, opening, closing):
        self.opening = opening
        self.closing = closing
        self.reset()

    def reset(self):
        self.active = False
        self.clear_task()

    def clear_task(self):
        self.depth = 0
        self.pending = []
        self.invalid = False

    def split(self, tokens, ids, special, decode, errors):
        speech, goals = [], []
        for token in tokens:
            if token == self.opening:
                if self.depth:
                    self.invalid = True
                    errors.append("nested_delegation")
                else:
                    pass
                self.depth += 1
            elif token == self.closing:
                if not self.depth:
                    errors.append("unexpected_delegation_close")
                    continue
                else:
                    pass
                self.depth -= 1
                if not self.depth:
                    if not self.invalid:
                        goal = decode(self.pending, skip_special_tokens=False).strip()
                        if goal:
                            goals.append(goal)
                        else:
                            errors.append("empty_delegation")
                    else:
                        pass
                    self.clear_task()
                else:
                    pass
            elif token == ids["turn_eos"]:
                if self.depth:
                    errors.append("unclosed_delegation_at_turn_end")
                    self.clear_task()
                else:
                    pass
            elif self.depth:
                if token in special:
                    self.invalid = True
                    errors.append("protocol_token_in_delegation")
                else:
                    self.pending.append(token)
            else:
                speech.append(token)
        return speech, goals

    def parse(self, tokens, ids, special, attributes, decode):
        """Follow native LLaDA-Live framing, retaining raw IDs for diagnostics."""
        names = {ids[name]: name for name in STATES}
        state = names.get(tokens[0], "invalid") if tokens else "invalid"
        chunk = bool(tokens and tokens[-1] == ids["im_end"])
        turn = ids["turn_eos"] in tokens
        errors, body, attrs = [], [], []
        if state == "listen":
            self.reset()
        else:
            pass
        if state == "invalid":
            errors.append("invalid_first_state")
        else:
            pass
        if not chunk:
            errors.append("missing_im_end")
        else:
            pass

        # A missing state may put the opening tag at offset zero. Keep
        # tracking a malformed task until its matching close, even across ticks.
        start = 0 if state == "invalid" else 1
        speech, goals = self.split(
            tokens[start : -1 if chunk else None], ids, special, decode, errors
        )
        for token in speech:
            if token in attributes and token in special:
                name = attributes[token]
                if self.active:
                    errors.append("attribute_in_continuation")
                else:
                    pass
                if body:
                    errors.append("attribute_after_body")
                else:
                    pass
                if name in attrs:
                    errors.append("duplicate_attribute")
                else:
                    pass
                attrs.append(name)
            elif token in special:
                errors.append("extra_protocol_token_in_body")
            else:
                body.append(token)
        if len(body) > 5:
            errors.append("more_than_5_body_tokens")
        else:
            pass
        if state in {"silence", "listen"}:
            if body or attrs or turn:
                errors.append("quiet_state_payload")
            else:
                pass
            if goals or self.opening in tokens:
                errors.append("delegation_in_quiet_state")
            else:
                pass
        else:
            pass
        if turn and (
            tokens[-2:] != [ids["turn_eos"], ids["im_end"]]
            or tokens.count(ids["turn_eos"]) != 1
        ):
            errors.append("turn_end_not_followed_by_chunk_end")
        else:
            pass
        if errors and self.depth:
            self.invalid = True
        else:
            pass
        if state == "invalid" or not chunk:
            body, attrs = [], []
        else:
            pass
        self.active = bool((self.active or body) and not turn and state != "listen")
        return dict(
            state=state,
            attributes=attrs,
            raw=decode(tokens, skip_special_tokens=False),
            token_ids=tokens,
            text=decode(body, skip_special_tokens=False),
            text_token_ids=body,
            turn_eos=turn,
            chunk_eos=chunk,
            protocol_errors=errors,
            delegation_started=self.opening in tokens,
            delegations=[] if errors else goals,
        )


CONVERSATION_FORMAT = "chatml_sft_v2"
ROLES = ("system", "user", "assistant", "tool")


def special_id(tokenizer, token):
    cache = getattr(tokenizer, "llada_live_chatml_ids", None)
    if cache is None:
        cache = {}
        tokenizer.llada_live_chatml_ids = cache
    else:
        pass
    if token not in cache:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or ids[0] not in tokenizer.all_special_ids:
            raise ValueError(
                f"Register {token} as an atomic special token before using {CONVERSATION_FORMAT}"
            )
        else:
            pass
        cache[token] = ids[0]
    else:
        pass
    return cache[token]


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def role_header_ids(tokenizer, role):
    if role not in ROLES:
        raise ValueError(f"Unsupported role: {role}")
    else:
        pass
    return [special_id(tokenizer, "<|im_start|>")] + encode(tokenizer, role + "\n")


class DuplexProtocol:
    """ChatML framing and streaming delegation parsing, one instance per call."""

    def __init__(self, tokenizer, spec):
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids)
        self.im_end = special_id(tokenizer, "<|im_end|>")
        self.tags = DelegationStream(
            special_id(tokenizer, "<delegation>"),
            special_id(tokenizer, "</delegation>"),
        )
        ids = {name: special_id(tokenizer, f"<{name}>") for name in STATES}
        ids.update(turn_eos=special_id(tokenizer, "<|turn_eos|>"), im_end=self.im_end)
        if (
            spec.get("format") != "chatml_duplex_imend_400ms5_strict_v2"
            or spec.get("ids") != ids
            or spec.get("chunk_ms") != 400
            or spec.get("max_text_tokens") != 5
            or spec.get("explicit_text_token_ids", True) is not True
            or tokenizer.eos_token_id != self.im_end
        ):
            raise ValueError("Expected a matching 400 ms duplex protocol and tokenizer")
        else:
            pass
        self.ids = ids
        vocab = tokenizer.get_vocab()
        self.attrs = {vocab[f"<|{a}|>"]: a for a in ATTRIBUTES if f"<|{a}|>" in vocab}
        self.pad = special_id(tokenizer, "<|audio_pad|>")
        start = special_id(tokenizer, "<|audio_start|>")
        end = special_id(tokenizer, "<|audio_end|>")
        self.boundaries = {special_id(tokenizer, token) for token in BOUNDARY_TOKENS}
        self.newline = encode(tokenizer, "\n")
        self.user = role_header_ids(tokenizer, "user") + [start]
        self.audio = [self.pad] * AUDIO_TOKENS_PER_CHUNK + [end]
        self.assistant = (
            [self.im_end] + self.newline + role_header_ids(tokenizer, "assistant")
        )

    def content(self, text):
        ids = encode(self.tokenizer, text)
        if self.boundaries.intersection(ids):
            raise ValueError(
                "Message content cannot introduce ChatML or audio boundaries"
            )
        else:
            pass
        return ids

    def system_ids(self, text):
        return (
            role_header_ids(self.tokenizer, "system")
            + self.content(text)
            + [self.im_end]
            + self.newline
        )

    def chunk_ids(self, first, prefix=""):
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")
        else:
            pass
        head = self.user if first else self.newline + self.user
        feedback = self.content("\n" + prefix) if prefix else []
        return head + self.audio + feedback + self.assistant, len(head)

    def reset(self):
        self.tags.reset()

    def parse(self, ids):
        parsed = self.tags.parse(
            ids, self.ids, self.special, self.attrs, self.tokenizer.decode
        )
        parsed["delegations"] = [dict(content=goal) for goal in parsed["delegations"]]
        return parsed
