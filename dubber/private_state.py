"""Atomic, per-user account storage. Windows credentials are encrypted with DPAPI."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import tempfile

from filelock import FileLock


def account_root():
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA', Path.home()/'AppData'/'Local'))/'IslamDubbingStudio'/'accounts'
    return Path(os.environ.get('XDG_CONFIG_HOME', Path.home()/'.config'))/'islam-dubbing'/'accounts'


def _dpapi(data, decrypt=False):
    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output = Blob()
    function = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
        raise OSError('Windows could not open the studio account store.')
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        ctypes.windll.kernel32.LocalFree(output.data)


class PrivateState:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else account_root()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root/'chatgpt.accounts'
        self.lock = FileLock(str(self.path)+'.lock')

    def read(self):
        if not self.path.exists():
            return {}
        data = self.path.read_bytes()
        if data.startswith(b'DPAPI\0'):
            data = _dpapi(data[6:], decrypt=True)
        return json.loads(data.decode('utf-8'))

    def write(self, state):
        data = json.dumps(state, ensure_ascii=False).encode('utf-8')
        if os.name == 'nt':
            data = b'DPAPI\0'+_dpapi(data)
        fd, name = tempfile.mkstemp(prefix='account-', dir=self.root)
        try:
            os.chmod(name, 0o600)
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)
