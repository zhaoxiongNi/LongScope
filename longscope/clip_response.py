"""Own the FFmpeg process and playback permit across the whole ASGI response."""

import asyncio
import logging

import anyio
from starlette.responses import StreamingResponse

logger = logging.getLogger(__name__)


class ClipResponse(StreamingResponse):
    def __init__(self, command, slots):
        super().__init__(iter(()), media_type="video/mp4")
        self.command = command
        self.slots = slots

    async def __call__(self, scope, receive, send):
        async with self.slots:
            process = None
            try:
                with anyio.CancelScope(shield=True):
                    process = await asyncio.create_subprocess_exec(
                        *self.command, stdout=asyncio.subprocess.PIPE
                    )
                first = await self.first_chunk(process, receive)
                if first is None:
                    return
                if not first:
                    raise RuntimeError("FFmpeg produced no clip bytes")

                async def stream():
                    yield first
                    while chunk := await process.stdout.read(65536):
                        yield chunk
                    if await process.wait():
                        raise RuntimeError(f"FFmpeg exited {process.returncode}")

                self.body_iterator = stream()
                await super().__call__(scope, receive, send)
            finally:
                if process is not None:
                    with anyio.CancelScope(shield=True):
                        try:
                            if process.returncode is None:
                                process.kill()
                        except ProcessLookupError:
                            pass
                        try:
                            await asyncio.wait_for(process.communicate(), timeout=5)
                        except TimeoutError:
                            logger.error(
                                "FFmpeg clip process %s did not reap in time",
                                process.pid,
                            )

    @staticmethod
    async def first_chunk(process, receive):
        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        read = asyncio.create_task(process.stdout.read(65536))
        disconnect = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait(
                (read, disconnect), timeout=20, return_when=asyncio.FIRST_COMPLETED
            )
            if disconnect in done:
                disconnect.result()
                return None
            if read not in done:
                raise TimeoutError("FFmpeg did not produce clip bytes in time")
            return read.result()
        finally:
            read.cancel()
            disconnect.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(read, disconnect, return_exceptions=True)
