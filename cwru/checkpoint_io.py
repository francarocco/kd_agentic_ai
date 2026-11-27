"""Buffered immutable checkpoint publication: 1 MiB writes, fsync and bounded I/O retries."""
import errno
import json
import os
from pathlib import Path
import time

import torch

CHUNK_BYTES = 1 << 20
_RETRYABLE = {errno.EFAULT, errno.EIO, errno.EINTR, errno.EAGAIN, errno.ESTALE, errno.ETIMEDOUT}


class BufferedWriter:
    """Give PyTorch a Python file object instead of its native filesystem writer."""
    def __init__(self, handle):
        self.handle = handle

    def write(self, data):
        view = memoryview(data)
        total = 0
        while total < len(view):
            count = self.handle.write(view[total:total + CHUNK_BYTES])
            if not count:
                raise OSError(errno.EIO, 'Checkpoint write made no progress')
            total += count
        return total

    def flush(self):
        self.handle.flush()

    def tell(self):
        return self.handle.tell()


def retryable(exc):
    if isinstance(exc, OSError):
        return exc.errno in _RETRYABLE
    if isinstance(exc, RuntimeError):
        return any(message in str(exc) for message in
                   ('iostream error', 'unexpected pos', 'file write failed'))
    return False


def save_once(path, value, tensor=False, attempts=5):
    """Retry failed temporary writes; publish complete artifacts exclusively."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # No existing final file, even an unreadable one, is ever replaced.
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.buffered.tmp')
    for attempt in range(attempts):
        try:
            with tmp.open('wb') as handle:
                writer = BufferedWriter(handle)
                if tensor:
                    torch.save(value, writer)
                else:
                    writer.write(json.dumps(value, indent=2).encode())
                writer.flush()
                os.fsync(handle.fileno())
            os.link(tmp, path)
            return
        except Exception as exc:
            if attempt + 1 >= attempts or not retryable(exc):
                raise
            print(f'Checkpoint I/O retry {attempt + 1}/{attempts}: {path}: {exc}', flush=True)
            time.sleep(min(10, attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)
