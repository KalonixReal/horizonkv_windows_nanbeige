"""xio cross-platform I/O tests, with the Windows emulation forced on Linux.

``force_emulation=True`` drives the exact lock-guarded lseek+read/write code
path that Windows uses (Windows has no os.pread/os.pwrite), so the port is
covered even when tests run on POSIX.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from horizonkv import xio


def test_pread_pwrite_roundtrip_emulated(tmp_path):
    """Windows-emulated positional I/O round-trips exactly."""
    p = tmp_path / "blk.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        payload = os.urandom(256 * 1024)
        assert xio.pwrite_all(fd, payload, 0, force_emulation=True) == len(payload)
        # second, disjoint write at a higher offset (sparse hole in between)
        tail = os.urandom(4 * 1024)
        xio.pwrite_all(fd, tail, 1024 * 1024, force_emulation=True)
        assert xio.pread_single(fd, len(payload), 0, force_emulation=True) == payload
        assert xio.pread_single(fd, len(tail), 1024 * 1024, force_emulation=True) == tail
        # EOF beyond file end
        with pytest.raises(EOFError):
            xio.pread_single(fd, 8, 1024 * 1024 + len(tail), force_emulation=True)
    finally:
        os.close(fd)


def test_pwrite_memoryview_emulated(tmp_path):
    p = tmp_path / "mv.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        mv = memoryview(os.urandom(70000))
        assert xio.pwrite_all(fd, mv, 4096, force_emulation=True) == 70000
        got = xio.pread_single(fd, 70000, 4096, force_emulation=True)
        assert got == bytes(mv)
    finally:
        os.close(fd)


def test_emulated_io_thread_safety(tmp_path):
    """Concurrent emulated positional I/O on one fd never interleaves."""
    p = tmp_path / "conc.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    blobs = [os.urandom(16384) for _ in range(16)]
    try:
        errs: list[BaseException] = []

        def worker(i: int):
            try:
                xio.pwrite_all(fd, blobs[i], i * 16384, force_emulation=True)
                got = xio.pread_single(fd, 16384, i * 16384, force_emulation=True)
                assert got == blobs[i]
            except BaseException as e:  # noqa: BLE001
                errs.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs, errs
    finally:
        os.close(fd)


def test_pread_all_native_and_emulated(tmp_path):
    p = tmp_path / "big.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        payload = os.urandom(512 * 1024)
        xio.pwrite_all(fd, payload, 0)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            got = xio.pread_all(fd, len(payload), 0, pool=pool)
            assert got == payload
            got2 = xio.pread_all(fd, len(payload), 0, pool=pool, parallel=False)
            assert got2 == payload
    finally:
        os.close(fd)


def test_parallel_block_reader(tmp_path):
    """Independent per-worker handles: real parallelism on every platform."""
    p = tmp_path / "spans.bin"
    payload = os.urandom(1024 * 1024)
    with open(p, "wb") as f:
        f.write(payload)
    with xio.ParallelBlockReader(p, workers=4) as rdr:
        spans = [(i * 65536, 65536) for i in range(16)]
        outs = rdr.read_spans(spans)
        assert b"".join(outs) == payload
        assert rdr.read(0, 1024) == payload[:1024]


def test_flock_roundtrip(tmp_path):
    """Advisory lock acquire / release (flock on POSIX, msvcrt on Windows)."""
    lock = tmp_path / "t.lock"
    fd = xio.open_fd(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        xio.flock(fd, xio.LOCK_EX)
        # exclusive lock is re-entrant within the same process on POSIX flock;
        # on Windows LK_LOCK would retry ~10s, so use the non-blocking probe
        xio.flock(fd, xio.LOCK_UN)
        assert xio.flock_nb(fd, xio.LOCK_EX)
        xio.flock_release(fd)
    finally:
        os.close(fd)


def test_ensure_fd_limit_noop_safety():
    """Best-effort fd-limit raise never raises."""
    xio.ensure_fd_limit(4096)
    xio.ensure_fd_limit(1 << 20)  # clamped, still fine


def test_sync_and_fsync_helpers(tmp_path):
    p = tmp_path / "s.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    xio.pwrite_all(fd, b"hello", 0)
    xio.sync_fd(fd)
    os.close(fd)
    xio.fsync_path(p)
    xio.fsync_dir(tmp_path)


def test_open_fd_binary_mode(tmp_path):
    """\n bytes survive unchanged (guards against CRLF text-mode corruption)."""
    p = tmp_path / "nl.bin"
    fd = xio.open_fd(p, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        blob = b"a\r\nb\nc\n\rd" * 1000
        xio.pwrite_all(fd, blob, 0)
        assert xio.pread_single(fd, len(blob), 0) == blob
    finally:
        os.close(fd)
