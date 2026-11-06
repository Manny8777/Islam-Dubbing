"""Serve previews without preventing a Windows render from replacing them."""
from contextlib import asynccontextmanager
import os

import anyio
from starlette.responses import FileResponse


def open_preview(path):
    """Keep an existing reader on the old file while its name is replaced."""
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    def opener(filename, flags):
        # READ | WRITE | DELETE sharing: Python's ordinary open omits DELETE,
        # which makes unlink/replace fail while a video response is in progress.
        handle = create(str(filename), 0x80000000, 0x1 | 0x2 | 0x4,
                        None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            close(handle)
            raise

    return open(path, "rb", opener=opener)


class PreviewFileResponse(FileResponse):
    @asynccontextmanager
    async def _open_file(self):
        # Shield acquisition as well as cleanup: cancellation between opening
        # and receiving the file object must not strand a Windows handle.
        with anyio.CancelScope(shield=True):
            file = anyio.wrap_file(await anyio.to_thread.run_sync(open_preview, self.path))
        try:
            yield file
        finally:
            with anyio.CancelScope(shield=True):
                await file.aclose()

    async def _handle_simple(self, send, send_header_only, send_pathsend):
        # Use our shared handle rather than delegating an ordinary open to the
        # ASGI server's optional path-send extension.
        await super()._handle_simple(send, send_header_only, False)
