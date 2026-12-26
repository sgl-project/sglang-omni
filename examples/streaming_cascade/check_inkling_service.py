"""Exercise the running Inkling service. Stdlib only; no checkpoint loading."""

import argparse
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18003")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as resp:
        model = json.load(resp)["data"][0]["id"]

    def post(path, payload):
        req = urllib.request.Request(
            base + path,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=90)

    def chat(prompt, **options):
        return post(
            "/v1/chat/completions",
            dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=192,
                **options,
            ),
        )

    with post(
        "/generate",
        {
            "input_ids": [1, 2, 3],
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        },
    ) as resp:
        result = json.load(resp)
        assert (
            len(result["output_ids"]) == result["meta_info"]["completion_tokens"] == 1
        )
        print("first token:", result["output_ids"])

    with chat("What is 19 + 23? Reply only with the final number.") as resp:
        message = json.load(resp)["choices"][0]["message"]["content"]
        assert message.strip().rstrip(".") == "42", message
        print("deterministic answer:", message)

    tool = {
        "type": "function",
        "function": {
            "name": "tts_start",
            "description": "Speak the given text",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }
    with chat(
        "Call tts_start with the exact text ORCHID.",
        stream=True,
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "tts_start"}},
    ) as resp:
        name = arguments = ""
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            for choice in json.loads(data)["choices"]:
                for call in choice["delta"].get("tool_calls") or []:
                    assert call["index"] == 0
                    function = call.get("function", {})
                    name += function.get("name") or ""
                    arguments += function.get("arguments") or ""
        else:
            raise AssertionError("SSE stream ended without [DONE]")
        assert name == "tts_start" and json.loads(arguments) == {"text": "ORCHID"}
        print("streamed tool:", name, arguments)

    with post(
        "/generate",
        {
            "text": "Hello, my name is",
            "sampling_params": {
                "temperature": 0.7,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
        },
    ) as resp:
        info = json.load(resp)["meta_info"]
        assert info["completion_tokens"] == 8
        assert info["spec_verify_ct"] > 0 and info["spec_num_proposed_drafts"] > 0
        print("DSpark verify steps:", info["spec_verify_ct"])


if __name__ == "__main__":
    main()
