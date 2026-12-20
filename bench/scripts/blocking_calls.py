"""Run the gateway in asyncio debug mode and log every callback that blocks the event loop
for longer than SLOW_MS (default 15). Use it with some load; see `make blocking`.

Debug mode itself makes everything several times slower, so this is for finding blocking
calls, not for measuring speed.
"""

import asyncio
import os
import time

import uvicorn

from infermesh.main import create_app


async def main() -> None:
    loop = asyncio.get_running_loop()
    loop.set_debug(True)
    loop.slow_callback_duration = float(os.environ.get("SLOW_MS", "15")) / 1000
    app = create_app()

    @app.get("/block")
    async def block() -> None:
        time.sleep(0.05)  # noqa: ASYNC251 - on purpose: proves that the detector works

    await uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8080, access_log=False)).serve()


if __name__ == "__main__":
    asyncio.run(main())
