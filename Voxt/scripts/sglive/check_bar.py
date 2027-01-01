"""Starts the gateway of an SGLive runtime with its bar, without a screen, a permission or a microphone.

scripts/sglive/check.sh runs it with the runtime's Python and a folder for a program in place of the bar. All else is
the runtime's own but what reads the screen and the keys. It ends with its input, as --supervised does.
"""

import subprocess
import sys
import types
from pathlib import Path

from gateway import config, supervised

BAR = """
import json, sys
for line in sys.stdin:
    event = json.loads(line)
    if event["type"] == "pointer_lock":
        print(json.dumps({"type": "bar_ack", "id": event["id"]}), flush=True)
"""


class Monitor:
    def __init__(self, callback: object) -> None:
        pass

    def stop(self) -> None:
        pass


class Page:
    def __init__(self, monitor: Monitor, hidden_process_id: int) -> None:
        self.monitor = monitor

    def initial_pointer(self) -> dict[str, object]:
        return {}


def start_bar(arguments: list[str], **options: object) -> subprocess.Popen[bytes]:
    if arguments[1:5] != ["-I", "-B", "-m", "gateway.bar.macos"]:
        raise RuntimeError(f"the bar would start with {arguments}")
    else:
        return subprocess.Popen([sys.executable, "-I", "-B", "-c", BAR], **options)


class Server(supervised.SupervisedServer):
    def __init__(self, *arguments: object) -> None:
        import gateway.bar.macos  # noqa: F401 (it loads; only its main opens a window)
        from gateway import native_client, server
        from gateway.session import bar_control

        built = Path(native_client.__file__).with_name("sglive-native-mic")
        if not built.is_file():
            raise RuntimeError("the runtime has no microphone program")
        else:
            pass
        server.InputMonitor, server.DesktopPage = Monitor, Page
        bar_control.subprocess = types.SimpleNamespace(
            Popen=start_bar, PIPE=subprocess.PIPE
        )
        super().__init__(*arguments)


supervised.SupervisedServer = Server
config.settings = config.from_command_line()
sys.exit(supervised.run())
