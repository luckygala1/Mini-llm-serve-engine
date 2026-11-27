"""Resume the pinned public W4 checkpoint from its existing Linux sparse file."""
import argparse
from email.utils import parsedate_to_datetime
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SIZE = 17646863912
SHA256 = "c99b7605df7431d56d1917c4e8487e62d2dad4e00d839fac2dc01beb7dcbbe91"
URL = ("https://hf-mirror.com/abihsoro/Qwen3.8-27B-AWQ-INT4/resolve/"
       "f2e0cac39907e7b1ed7fdb210363dd33cc18f993/model.safetensors")
CHUNK = 32 * 1024**2


def allocated(fd, start, stop):
    try:
        return (os.lseek(fd, start, os.SEEK_DATA) == start
                and os.lseek(fd, start, os.SEEK_HOLE) >= stop)
    except OSError as exc:
        if exc.errno in (errno.ENXIO, errno.EINVAL, errno.ENOTSUP):
            return False
        raise


def retry_delay(header, attempt):
    delay = min(60 * 2**attempt, 600)
    if header:
        try:
            requested = int(header)
        except ValueError:
            try:
                requested = parsedate_to_datetime(header).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                return delay
        delay = max(delay, requested)
    return delay


def resume(directory):
    final = directory / "model.safetensors"
    if final.exists():
        with final.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise ValueError("Existing checkpoint checksum mismatch")
        print("Verified", SHA256, flush=True)
        return
    partial = directory / "model.safetensors.partial"
    with partial.open("r+b", buffering=0) as file:
        fd = file.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_size > SIZE:
            raise ValueError("Partial file exceeds pinned length")
        missing = []
        for start in range(0, SIZE, CHUNK):
            stop = min(start + CHUNK, SIZE)
            if not allocated(fd, start, stop):
                missing.append((start, stop))

        def fetch(bounds):
            start, stop = bounds
            interval = f"{start}-{stop-1}"
            request = Request(f"{URL}?bytes={interval}", headers={
                "Range": f"bytes={interval}", "Accept-Encoding": "identity"})
            for attempt in range(8):
                try:
                    with urlopen(request, timeout=60) as response:
                        if response.status != 206 or response.headers["Content-Range"] != f"bytes {interval}/{SIZE}":
                            raise ValueError("Invalid range response")
                        pos = start
                        while pos < stop:
                            buf = response.read(min(1024**2, stop-pos))
                            if not buf or os.pwrite(fd, buf, pos) != len(buf):
                                raise OSError("Incomplete range")
                            pos += len(buf)
                    return stop-start
                except HTTPError as error:
                    if error.code not in (429, 500, 502, 503, 504) or attempt == 7:
                        raise
                    delay = retry_delay(error.headers.get("Retry-After"), attempt)
                    print(f"HTTP {error.code} for {interval}; waiting {delay:.0f}s", flush=True)
                    error.close()
                    time.sleep(delay)
                except OSError:
                    if attempt >= 2:
                        raise
                    time.sleep(2**attempt)

        done = SIZE - sum(b-a for a, b in missing)
        print("Allocated bytes reused pending full hash:", done, flush=True)
        for bounds in missing:
            done += fetch(bounds)
            print("Completed bytes:", done, flush=True)
        os.fsync(fd)
        file.seek(0)
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("Checkpoint checksum mismatch; partial file retained")
        os.link(partial, final)
        print("Verified", SHA256, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    resume(parser.parse_args().directory)
