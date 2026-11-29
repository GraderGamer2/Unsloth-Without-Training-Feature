# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checks a cached .pt or .bin against the Hub LFS sha256; unanswerable cases (offline, no LFS
record, error) stay unverified so safetensors load first; never raises."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

if TYPE_CHECKING:
    from hub.utils.hf_tokens import HfTokenArg

ENV_DISABLE = "UNSLOTH_REUSE_CACHED_PICKLE_WEIGHTS"
_CHUNK = 8 * 1024 * 1024
# Hub misses retry after _MISS_TTL_S, branch answers after _MUTABLE_TTL_S; commit-id answers never expire.
_MISS_TTL_S = 60.0
_MUTABLE_TTL_S = 300.0
_FILE_NAME = "weight_sha256.json"
_MAX_ENTRIES = 512

_lock = threading.Lock()
_hub: dict = {}
_local: dict = {}
_persisted: Optional[dict] = None


def reuse_enabled() -> bool:
    return (os.environ.get(ENV_DISABLE) or "").strip().lower() not in ("0", "false", "no", "off")


def _offline() -> bool:
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001 - no hub library: nothing to compare against
        return True


def _remember_hub(key, value) -> None:
    # Caller holds _lock; pinned revisions and negative answers share the same bound.
    _hub.pop(key, None)
    _hub[key] = value
    while len(_hub) > _MAX_ENTRIES:
        _hub.pop(next(iter(_hub)))


def hub_sha256s(
    repo_id: Optional[str],
    filenames: Iterable[str],
    *,
    revision: Optional[str] = None,
    token: HfTokenArg = None,
) -> dict:
    """``{filename: sha256}`` for the LFS files of ``repo_id`` among ``filenames``, one Hub call for the uncached
    ones. A file the Hub stores without an LFS record, or any failure, is simply absent from the answer."""
    names = [str(n) for n in dict.fromkeys(filenames) if n]
    if not repo_id or not names or _offline():
        return {}
    from hub.utils.hf_tokens import normalize_token, token_fingerprint

    token = normalize_token(token)
    prefix = (repo_id, revision, token_fingerprint(token))
    now = time.monotonic()
    pinned = (
        bool(revision)
        and len(str(revision)) == 40
        and all(c in "0123456789abcdef" for c in str(revision))
    )
    out: dict = {}
    wanted: list = []
    with _lock:
        for name in names:
            key = (*prefix, name)
            hit = _hub.get(key)
            if (
                hit is None
                or (hit[0] is None and now - hit[1] > _MISS_TTL_S)
                or (not pinned and now - hit[1] > _MUTABLE_TTL_S)
            ):
                wanted.append(name)
            else:
                _remember_hub(key, hit)
                if hit[0]:
                    out[name] = hit[0]
    if not wanted:
        return out
    answered: dict = {}
    try:
        from huggingface_hub import HfApi
        for entry in HfApi().get_paths_info(
            repo_id, wanted, revision = revision, token = token
        ):
            lfs = getattr(entry, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            path = getattr(entry, "path", None)
            if path and isinstance(sha, str) and len(sha) == 64:
                answered[path] = sha.lower()
    except Exception:  # noqa: BLE001 - offline, gated, rate limited: unverified, retried later
        with _lock:
            for name in wanted:
                _remember_hub((*prefix, name), (None, now))
        return out
    with _lock:
        for name in wanted:
            sha = answered.get(name)
            _remember_hub((*prefix, name), (sha or None, now))
            if sha:
                out[name] = sha
    return out


def _store_path() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / _FILE_NAME
    except Exception:  # noqa: BLE001 - outside the Studio backend: memory only
        return None


def _load_persisted() -> dict:
    global _persisted
    if _persisted is None:
        _persisted = {}
        path = _store_path()
        try:
            if path is not None and path.is_file():
                data = json.loads(path.read_text(encoding = "utf-8"))
                if isinstance(data, dict):
                    # Older size/mtime-only records cannot establish file identity.
                    _persisted = {
                        k: v for k, v in list(data.items())[-_MAX_ENTRIES:]
                        if isinstance(v, list) and len(v) == 6
                        and all(type(v[i]) is int for i in (0, 1, 3, 4, 5))
                        and isinstance(v[2], str) and len(v[2]) == 64
                    }
        except Exception:  # noqa: BLE001 - a bad record file is an empty one
            _persisted = {}
    return _persisted


def _save_persisted(data: dict) -> None:
    path = _store_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        keep = dict(list(data.items())[-_MAX_ENTRIES:])
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(keep), encoding = "utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - the digest is still remembered in memory
        pass


def _file_identity(st) -> tuple[int, int, int, int, int]:
    return (st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino, st.st_ctime_ns)


def _remember_local(key, value) -> None:
    _local.pop(key, None)
    _local[key] = value
    while len(_local) > _MAX_ENTRIES:
        _local.pop(next(iter(_local)))


def file_sha256(path: str) -> Optional[str]:
    """Hash bytes (following symlinks); reuse only a matching file identity."""
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError:
        return None
    identity = _file_identity(st)
    key = (real, *identity)
    with _lock:
        hit = _local.get(key)
        if hit is not None:
            return hit
        rec = _load_persisted().get(real)
        if rec and (rec[0], rec[1], *rec[3:]) == identity:
            _remember_local(key, rec[2])
            return rec[2]
    digest = hashlib.sha256()
    try:
        with open(real, "rb") as handle:
            if _file_identity(os.fstat(handle.fileno())) != identity:
                return None
            # Reuse one buffer rather than allocating an 8 MiB bytes object per read.
            buffer = bytearray(min(_CHUNK, max(1, identity[0])))
            view = memoryview(buffer)
            while (length := handle.readinto(buffer)):
                digest.update(view[:length])
            if _file_identity(os.fstat(handle.fileno())) != identity:
                return None
        if _file_identity(os.stat(real)) != identity:
            return None
    except OSError:
        return None
    sha = digest.hexdigest()
    with _lock:
        _remember_local(key, sha)
        data = _load_persisted()
        data.pop(real, None)
        data[real] = [identity[0], identity[1], sha, *identity[2:]]
        while len(data) > _MAX_ENTRIES:
            data.pop(next(iter(data)))
        _save_persisted(data)
    return sha


def cached_copy_matches_hub(
    repo_id: Optional[str],
    filename: Optional[str],
    path: Optional[str],
    *,
    revision: Optional[str] = None,
    token: HfTokenArg = None,
    expected: Optional[str] = None,
) -> bool:
    """True only when the Hub records an sha256 for ``repo_id/filename`` and ``path`` hashes to it."""
    if not reuse_enabled() or not repo_id or not filename or not path:
        return False
    try:
        sha = expected or hub_sha256s(repo_id, [filename], revision = revision, token = token).get(
            filename
        )
        if not sha:
            return False
        # Hash the bytes, not the blob name: Xet/etag blob names are not the file's sha256.
        return file_sha256(path) == sha
    except Exception:  # noqa: BLE001 - unverified
        return False
