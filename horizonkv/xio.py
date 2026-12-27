"""HorizonKV cross-platform positioned file I/O (Windows / macOS / Linux).

HorizonKV's native NVMe L4 path is built on POSIX positional I/O
(``os.pread``/``os.pwrite``), page-cache eviction hints
(``posix_fadvise(POSIX_FADV_DONTNEED)``), macOS ``F_NOCACHE``, and
``fcntl.flock`` advisory locks.  None of those exist on Windows, where

  * ``os.pread`` / ``os.pwrite`` are missing entirely,
  * ``os.open`` must pass ``O_BINARY`` to disable CRT text-mode CRLF
    translation (otherwise binary KV blocks are silently corrupted),
  * ``fcntl`` / ``resource`` / ``posix_fadvise`` do not exist,
  * cross-process advisory locks must use ``msvcrt.locking`` byte-range
    locks instead of ``flock``,
  * the CRT file-descriptor table defaults to 512 entries
    (raised here via ``msvcrt.setmaxstdio``).

This module provides the portable shims used by every HorizonKV backend:

  * :func:`open_fd`          -- ``os.open`` + ``O_BINARY | O_NOINHERIT`` on
                                 Windows + optional macOS ``F_NOCACHE`` hint.
  * :func:`pread_single` / :func:`pwrite_all`
                              -- positional read/write.  Native ``os.pread`` /
                                 ``os.pwrite`` where available; on Windows a
                                 per-fd lock-guarded ``lseek`` + ``read`` /
                                 ``write`` loop (a single writer per fd, so a
                                 mutex restores atomicity).
  * :func:`pread_all`        -- large positional read, optionally fanned out
                                 over a thread pool.  On Windows the emulated
                                 positional read serializes on the per-fd lock,
                                 so the pool degenerates to a sequential read
                                 (correct, just not parallel); use
                                 :class:`ParallelBlockReader` for true
                                 queue-depth parallelism (one independent
                                 handle per worker thread).
  * :class:`ParallelBlockReader`
                              -- path-based parallel reader with N independent
                                 OS handles + worker threads; works on every
                                 platform and is the preferred way to fetch
                                 scattered L4 candidate blocks on Windows.
  * :func:`drop_page_cache`  -- ``POSIX_FADV_DONTNEED`` on Linux.  On Windows
                                 the OS page cache is *standby-list managed*
                                 and reclaimed under memory pressure, so this
                                 is a documented no-op; persistent working-set
                                 RAM stays bounded because Windows ages cached
                                 pages out of the working set automatically.
  * :func:`flock` / :func:`flock_nb`
                              -- ``fcntl.flock`` where available; Windows
                                 ``msvcrt.locking`` byte-range emulation.
                                 Windows byte-range locks are exclusive-only,
                                 so shared locks degrade to exclusive (safe
                                 for HorizonKV's reader-pin use case, but
                                 note it when porting lock-heavy code).
  * :func:`ensure_fd_limit`  -- ``RLIMIT_NOFILE`` bump on POSIX,
                                 ``msvcrt.setmaxstdio`` on Windows.

Every helper degrades gracefully: on non-native platforms hints become no-ops
and the lock functions raise only if the underlying OS call fails.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

__all__ = [
    "IS_WINDOWS",
    "IS_DARWIN",
    "IS_LINUX",
    "HAS_PREAD",
    "HAS_FADVISE",
    "open_fd",
    "ensure_fd_limit",
    "enable_direct_io_hints",
    "drop_page_cache",
    "sync_fd",
    "fsync_path",
    "fsync_dir",
    "pread_single",
    "pwrite_all",
    "pread_all",
    "ParallelBlockReader",
    "flock",
    "flock_nb",
    "flock_release",
    "LOCK_SH",
    "LOCK_EX",
    "LOCK_UN",
]

IS_WINDOWS = sys.platform == "win32"
IS_DARWIN = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

HAS_PREAD = hasattr(os, "pread") and hasattr(os, "pwrite")
HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

# --- optional platform modules -------------------------------------------------
try:  # POSIX
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

try:  # Windows
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

try:  # POSIX
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None

# macOS F_NOCACHE (fcntl); harmless default of 48 on other BSDs.
_F_NOCACHE = getattr(_fcntl, "F_NOCACHE", 48) if _fcntl is not None else 48

# Lock modes (normalized across platforms).
LOCK_SH = 1
LOCK_EX = 2
LOCK_UN = 3

# Per-fd locks for emulated positional I/O on Windows.  fd numbers are reused
# by the OS after close(); a lock object keyed by the int stays *correct*
# (it only serializes whoever currently holds that fd number), and the table
# stays tiny (HorizonKV opens at most a few hundred files).
_FD_LOCKS: dict[int, threading.Lock] = {}
_FD_LOCKS_GUARD = threading.Lock()


def _fd_lock(fd: int) -> threading.Lock:
    with _FD_LOCKS_GUARD:
        lock = _FD_LOCKS.get(fd)
        if lock is None:
            lock = _FD_LOCKS[fd] = threading.Lock()
        return lock


def open_fd(path: os.PathLike | str, flags: int, mode: int = 0o600, *, uncached: bool = False) -> int:
    """``os.open`` that is binary-safe on Windows.

    Windows' C runtime opens files in *text mode* unless ``O_BINARY`` is
    passed, which would translate ``\\n`` <-> ``\\r\\n`` inside packed KV
    block files and silently corrupt them.  This wrapper always ORs in
    ``O_BINARY | O_NOINHERIT`` on Windows.  With ``uncached=True`` the macOS
    ``F_NOCACHE`` hint is applied (no-op elsewhere).
    """
    if IS_WINDOWS:
        flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
    fd = os.open(os.fspath(path), flags, mode)
    if uncached:
        enable_direct_io_hints(fd)
    return fd


def ensure_fd_limit(min_limit: int = 4096) -> None:
    """Best-effort raise of the per-process open-file limit.

    POSIX: bumps ``RLIMIT_NOFILE`` up to ``min_limit`` (capped by the hard
    limit).  Windows: raises the CRT ``stdio`` handle cap via
    ``msvcrt.setmaxstdio`` (max 8192).  Never raises on failure.
    """
    if _resource is not None and hasattr(_resource, "RLIMIT_NOFILE"):
        try:
            soft, hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            target = min(max(soft, min_limit), hard if hard != _resource.RLIM_INFINITY else min_limit)
            if target > soft:
                _resource.setrlimit(_resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            pass
        return
    if _msvcrt is not None and hasattr(_msvcrt, "setmaxstdio"):
        try:
            if _msvcrt.getmaxstdio() < min(min_limit, 8192):
                _msvcrt.setmaxstdio(min(min_limit, 8192))
        except Exception:
            pass


def enable_direct_io_hints(fd: int) -> None:
    """Apply OS-specific page-cache bypass hints (macOS ``F_NOCACHE``).

    On Linux use :func:`drop_page_cache` after reads/writes; on Windows the
    page cache is a reclaimable standby list, so there is no equivalent hint
    and persistent working-set memory stays bounded without one.
    """
    if IS_DARWIN and _fcntl is not None and fd >= 0:
        try:
            _fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


def drop_page_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    """Evict page-cache pages on Linux (``POSIX_FADV_DONTNEED``).

    No-op on macOS (``F_NOCACHE`` covers it) and Windows (standby-list
    managed; pages are reclaimed under memory pressure automatically).
    """
    if HAS_FADVISE and fd >= 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def sync_fd(fd: int) -> None:
    """Flush dirty buffers of ``fd`` (``fdatasync`` where available)."""
    if fd < 0:
        return
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)  # Windows: FlushFileBuffers
    except Exception:
        pass


def fsync_path(path: os.PathLike | str) -> None:
    """Best-effort fsync of an existing file by path."""
    try:
        fd = open_fd(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def fsync_dir(path: os.PathLike | str) -> None:
    """Best-effort fsync of a directory (durability after ``os.replace``)."""
    if IS_WINDOWS:
        # Windows directories cannot be opened via os.open + fsync; the
        # metadata journaling of NTFS + file fsync is the practical floor.
        return
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def pread_single(fd: int, size: int, offset: int, *, force_emulation: bool = False) -> bytes:
    """Positional single read of exactly ``size`` bytes (EOF raises)."""
    if size <= 0:
        return b""
    if HAS_PREAD and not force_emulation:
        chunks: list[bytes] = []
        got = 0
        while got < size:
            chunk = os.pread(fd, size - got, offset + got)
            if not chunk:
                raise EOFError(
                    f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})"
                )
            chunks.append(chunk)
            got += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    # Windows emulation: lock the fd so concurrent emulated positional I/O on
    # the same descriptor cannot interleave seek/read pairs.
    with _fd_lock(fd):
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        got = 0
        while got < size:
            chunk = os.read(fd, size - got)
            if not chunk:
                raise EOFError(
                    f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})"
                )
            chunks.append(chunk)
            got += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def pwrite_all(
    fd: int,
    data: bytes | memoryview,
    offset: int,
    *,
    drop_cache: bool = False,
    force_emulation: bool = False,
) -> int:
    """Positional write of the full buffer; returns the number of bytes written."""
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    total = len(mv)
    if total == 0:
        return 0
    if HAS_PREAD and not force_emulation:
        written = 0
        while written < total:
            n = os.pwrite(fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError(f"Short pwrite at offset {offset + written}")
            written += n
    else:
        with _fd_lock(fd):
            os.lseek(fd, offset, os.SEEK_SET)
            written = 0
            while written < total:
                n = os.write(fd, mv[written:])
                if n <= 0:
                    raise OSError(f"Short write at offset {offset + written}")
                written += n
    if drop_cache and IS_LINUX:
        drop_page_cache(fd, offset, total)
    return total


_PARALLEL_PREAD_MIN_BYTES = 256 * 1024
_PARALLEL_PREAD_CHUNK_MIN = 128 * 1024


def pread_all(
    fd: int,
    size: int,
    offset: int,
    *,
    pool: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    drop_cache: bool = False,
    parallel: bool = True,
) -> bytes:
    """Large positional read, optionally fanned out over a thread pool.

    Mirrors ``torch_mla._pread_all``: on POSIX with native ``os.pread``,
    reads >= 256 KiB are split across up to 16 pool workers.  On Windows
    (emulated positional reads) the per-fd lock serializes workers, so the
    read is performed sequentially (still correct); use
    :class:`ParallelBlockReader` for real parallelism there.
    """
    if size <= 0:
        return b""
    use_parallel = (
        parallel
        and HAS_PREAD
        and pool is not None
        and size >= _PARALLEL_PREAD_MIN_BYTES
        and not threading.current_thread().name.startswith("hkv-nvme")
    )
    if not use_parallel:
        data = pread_single(fd, size, offset)
    else:
        n_workers = min(16, max(2, size // _PARALLEL_PREAD_CHUNK_MIN))
        step = (size + n_workers - 1) // n_workers
        ranges = [
            (offset + i * step, min(step, size - i * step))
            for i in range(n_workers)
            if i * step < size
        ]
        futs = [pool.submit(pread_single, fd, r[1], r[0]) for r in ranges]
        # Wait for ALL workers before propagating any exception so the fd is
        # never closed mid-read.
        concurrent.futures.wait(futs)
        data = b"".join(f.result() for f in futs)
    if drop_cache and IS_LINUX:
        drop_page_cache(fd, offset, size)
    return data


class ParallelBlockReader:
    """Path-based parallel block reader with independent per-worker handles.

    Opening one handle per worker sidesteps the shared file pointer entirely,
    so this works on Windows (where ``os.pread`` does not exist) as well as
    on POSIX.  ``read_spans`` coalesces nothing - it simply fans the given
    byte spans across workers; callers are expected to pass block-aligned
    spans (HorizonKV L4 blocks are fixed-size records).
    """

    def __init__(self, path: os.PathLike | str, workers: int = 4, *, uncached: bool = True):
        self.path = os.fspath(path)
        self._n_workers = max(1, int(workers))
        self._fds: list[int] = [
            open_fd(self.path, os.O_RDONLY, uncached=uncached) for _ in range(self._n_workers)
        ]
        self._locks: list[threading.Lock] = [threading.Lock() for _ in range(self._n_workers)]
        self._rr = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._n_workers, thread_name_prefix="hkv-reader"
        )

    def _read_with_handle(self, idx: int, offset: int, size: int) -> bytes:
        with self._locks[idx]:
            return pread_single(self._fds[idx], size, offset)

    def read(self, offset: int, size: int) -> bytes:
        """Single positional read on the next worker handle (round-robin)."""
        idx = self._rr % self._n_workers
        self._rr += 1
        return self._read_with_handle(idx, offset, size)

    def read_spans(self, spans: Sequence[tuple[int, int]]) -> list[bytes]:
        """Read a list of ``(offset, size)`` spans in parallel (order kept)."""
        spans = [(int(o), int(n)) for o, n in spans if int(n) > 0]
        if not spans:
            return []
        if self._n_workers == 1 or len(spans) == 1:
            return [self._read_with_handle(i % self._n_workers, o, n) for o, n in spans]
        futs = [
            self._pool.submit(self._read_with_handle, i % self._n_workers, o, n)
            for i, (o, n) in enumerate(spans)
        ]
        results = []
        errors: list[BaseException] = []
        for f in futs:
            try:
                results.append(f.result())
            except BaseException as e:  # noqa: BLE001 - re-raise first error after drain
                errors.append(e)
        if errors:
            raise errors[0]
        return results

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for fd in self._fds:
            try:
                os.close(fd)
            except Exception:
                pass
        self._fds = []

    def __enter__(self) -> "ParallelBlockReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --- advisory file locking ------------------------------------------------------


def _msvcrt_mode(op: int) -> int:
    if op == LOCK_UN:
        return _msvcrt.LK_UNLCK
    # msvcrt byte-range locks are exclusive-only; shared degrades to exclusive.
    return _msvcrt.LK_LOCK


def flock(fd: int, op: int) -> None:
    """Blocking advisory lock (``fcntl.flock`` semantics).

    Windows: ``msvcrt.locking`` on the first byte of the file (locks the
    byte range at the *current* position, so the fd must be a dedicated
    lock file - HorizonKV only ever locks ``.lock`` files).  ``LK_LOCK``
    retries for ~10 s and then raises.
    """
    if _fcntl is not None:
        flag = (
            (_fcntl.LOCK_SH if op == LOCK_SH else 0)
            | (_fcntl.LOCK_EX if op == LOCK_EX else 0)
            | (_fcntl.LOCK_UN if op == LOCK_UN else 0)
        )
        _fcntl.flock(fd, flag)
        return
    if _msvcrt is not None:
        if op == LOCK_UN:
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
            return
        os.lseek(fd, 0, os.SEEK_SET)
        _msvcrt.locking(fd, _msvcrt_mode(op), 1)
        return
    raise OSError("Advisory file locking is not available on this platform")


def flock_nb(fd: int, op: int) -> bool:
    """Non-blocking advisory lock attempt; returns ``True`` when acquired."""
    if _fcntl is not None:
        flag = (
            (_fcntl.LOCK_SH if op == LOCK_SH else 0)
            | (_fcntl.LOCK_EX if op == LOCK_EX else 0)
            | (_fcntl.LOCK_UN if op == LOCK_UN else 0)
        ) | _fcntl.LOCK_NB
        try:
            _fcntl.flock(fd, flag)
            return True
        except (BlockingIOError, OSError):
            return False
    if _msvcrt is not None:
        if op == LOCK_UN:
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
            return True
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            _msvcrt.locking(fd, _msvcrt.LK_NBLCK if op == LOCK_EX else _msvcrt.LK_NBRLCK, 1)
            return True
        except OSError:
            return False
    raise OSError("Advisory file locking is not available on this platform")


def flock_release(fd: int) -> None:
    """Release a lock taken with :func:`flock` / :func:`flock_nb`."""
    flock(fd, LOCK_UN)
