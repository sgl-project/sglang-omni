"""Start the gateway: python -m gateway --help."""

import json
import sys

from gateway import config

STARTUP_FAILURE = 3


def print_permissions() -> None:
    # Only a Mac has the packages this imports.
    from gateway.desktop.permissions import read_permissions

    print(json.dumps(read_permissions()))


def run_native_server(host: str, port: int) -> int:
    import uvicorn
    from gateway import server

    uvicorn_server = uvicorn.Server(uvicorn.Config(server.app, host=host, port=port))
    failed = False

    def stop_server(session_failed: bool = False) -> None:
        nonlocal failed
        failed = failed or session_failed
        uvicorn_server.should_exit = True

    server.shutdown_server = stop_server
    try:
        uvicorn_server.run()
    except KeyboardInterrupt:
        pass
    finally:
        if server.shutdown_server is stop_server:
            server.shutdown_server = None
    if not uvicorn_server.started:
        return STARTUP_FAILURE
    return 1 if failed else 0


if __name__ == "__main__":
    # The other modules read the settings when they are imported, so import the server after this.
    config.settings = config.from_command_line()
    if config.settings.permissions:
        print_permissions()
    elif config.settings.supervised:
        from gateway import supervised

        sys.exit(supervised.run())
    elif config.settings.native_client:
        sys.exit(run_native_server(config.settings.host, config.settings.port))
    else:
        import uvicorn

        uvicorn.run(
            "gateway.server:app", host=config.settings.host, port=config.settings.port
        )
