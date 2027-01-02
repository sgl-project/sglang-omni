"""Check one Wayland monitor without model services, input access or saved frames.

On Ubuntu install gir1.2-xdp-1.0, python3-gst-1.0, gstreamer1.0-pipewire and
gstreamer1.0-plugins-good. Run python3 tests/portal_run.py in the desktop
session. Share a monitor, then stop sharing from the system indicator.
"""

import gi

gi.require_version("Gst", "1.0")
gi.require_version("Xdp", "1.0")
from gi.repository import Gio, GLib, Gst, Xdp


def wait(start, finish, *args):
    loop = GLib.MainLoop()
    result = []

    def ready(source, response, data):
        result.append(response)
        loop.quit()

    start(*args, None, ready, None)
    loop.run()
    return finish(result[0])


def capture(session):
    [(node, _)] = session.get_streams().unpack()
    fd = session.open_pipewire_remote()
    pipeline = Gst.parse_launch(
        f"pipewiresrc fd={fd} path={node} keepalive-time=200 ! "
        "videoconvert ! jpegenc quality=55 ! appsink name=frames max-buffers=1 drop=true"
    )
    frames = pipeline.get_by_name("frames")
    context = GLib.MainContext.default()
    count = 0
    try:
        pipeline.set_state(Gst.State.PLAYING)
        while count < 300:
            sample = frames.emit("try-pull-sample", 2 * Gst.SECOND)
            while context.pending():
                context.iteration(False)
            if session.get_session_state() != Xdp.SessionState.ACTIVE:
                print(f"Sharing stopped after {count} frames")
                return
            if not sample:
                raise RuntimeError("No PipeWire frame within two seconds")
            if count == 0:
                caps = sample.get_caps().get_structure(0)
                print("First JPEG:", caps.get_value("width"), caps.get_value("height"))
            count += 1
        print(f"Captured {count} frames")
    finally:
        pipeline.set_state(Gst.State.NULL)


def main():
    Gst.init(None)
    portal = Xdp.Portal.new()
    session = wait(
        portal.create_screencast_session,
        portal.create_screencast_session_finish,
        Xdp.OutputType.MONITOR,
        Xdp.ScreencastFlags.NONE,
        Xdp.CursorMode.HIDDEN,
        Xdp.PersistMode.NONE,
        None,
    )
    try:
        wait(session.start, session.start_finish, None)
        capture(session)
    finally:
        session.close()


if __name__ == "__main__":
    try:
        main()
    except GLib.Error as error:
        if not error.matches(Gio.io_error_quark(), Gio.IOErrorEnum.CANCELLED):
            raise
        print("Screen sharing cancelled")
