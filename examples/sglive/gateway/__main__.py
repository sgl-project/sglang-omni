"""Start the gateway: python -m gateway --help."""

import uvicorn
from gateway import config

if __name__ == "__main__":
    # The other modules read the settings when they are imported, so uvicorn imports the server after this.
    config.settings = config.from_command_line()
    uvicorn.run(
        "gateway.server:app", host=config.settings.host, port=config.settings.port
    )
