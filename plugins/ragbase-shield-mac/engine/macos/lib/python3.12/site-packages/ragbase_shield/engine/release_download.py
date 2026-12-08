"""0.4.5: direct download of a published model release. The ONLY network client of the library.

Shield makes no network call at run time. ``ragbase-shield ner download`` is the one step that a user starts to
fetch the optional models of Précis. Most models come through ``huggingface_hub``. The fine-tuned English member
comes from its immutable GitHub release and is read here.

Limits, checked by tests (``tests/test_local_only.py``, ``tests/test_v045_ft2_download.py``):
- only ``ner.download_model`` imports this module;
- the initial address must be under ``RELEASE_PREFIX`` and redirects must stay on HTTPS;
- each file must have its published size and SHA-256, and the snapshot folder appears only when every file is
  right (one rename), so an interrupted or wrong download leaves nothing that Shield would use.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Optional

#: The public repository of the RAGbase Shield model releases (immutable releases).
RELEASE_PREFIX = "https://github.com/ragbase/ragbase-shield-models/releases/download/"

_BAD = ("..", "?", "#", "@", "\\", " ", "\t", "\n", "\r", "%")


def check_url(url: str) -> str:
    """The release address without a final ``/``, or ``ValueError`` when it is not ``RELEASE_PREFIX`` followed by
    one plain tag (no ``/``, ``..``, query, fragment, user part, escape or space)."""
    tag = url[len(RELEASE_PREFIX):].rstrip("/") if url.startswith(RELEASE_PREFIX) else ""
    if not tag or "/" in tag or any(b in tag for b in _BAD):
        raise ValueError(f"refused download address: {url!r} (only {RELEASE_PREFIX}<tag>)")
    return RELEASE_PREFIX + tag


def tls_context() -> ssl.SSLContext:
    """TLS context: the CA file of ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE`` when set, else the certifi bundle
    (installed with huggingface_hub), else the system store."""
    cafile: Optional[str] = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if not cafile:
        try:
            import certifi  # type: ignore

            cafile = certifi.where()
        except Exception:  # noqa: BLE001  # no certifi: the system store
            cafile = None
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib resolves relative locations before calling redirect_request.
        if not newurl.lower().startswith("https://"):
            raise urllib.error.URLError("release redirect must use HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _urlopen(req: urllib.request.Request, ctx: ssl.SSLContext):
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), _HTTPSRedirect())
    return opener.open(req, timeout=60)


def _publish(snapshot: Path, final: Path, backup: Path) -> None:
    try:
        if final.exists():
            os.rename(final, backup)
        os.replace(snapshot, final)
    except BaseException:
        if backup.exists():
            os.rename(backup, final)
        raise


def fetch_release(url: str, files: Iterable[tuple[str, int, str]], final: Path, *, key: str, user_agent: str,
                  log_fn: Callable[[str], None]) -> None:
    """Download each ``(name, size, sha256)`` of ``files`` from ``url/<name>`` into the folder ``final``.

    The files go to a temporary folder next to ``final``. ``final`` is replaced only when every file has its
    published size and SHA-256. Raises ``RuntimeError`` (nothing installed) on a wrong file or a network error."""
    base = check_url(url)
    files = tuple(files)
    tmp = None
    published = False
    try:
        ctx = tls_context()
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{final.name[:8]}-", dir=str(final.parent)))
        snapshot = tmp / "new"
        backup = tmp / "previous"
        snapshot.mkdir()
        for name, size, sha in files:
            if not name or name.startswith(".") or any(c in name for c in "/\\:"):
                raise RuntimeError(f"{key}: refused file name {name!r}. Nothing was installed.")
            h = hashlib.sha256()
            n = 0
            req = urllib.request.Request(f"{base}/{name}", headers={"User-Agent": user_agent})
            with _urlopen(req, ctx) as resp, open(snapshot / name, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > size:
                        break
                    h.update(chunk)
                    out.write(chunk)
            if n != size or h.hexdigest() != sha:
                raise RuntimeError(f"{key}: {name} differs from the published file ({n} bytes, SHA-256 "
                                   f"{h.hexdigest()[:12]}...; expected {size} bytes, {sha[:12]}...). Nothing was "
                                   f"installed.")
            log_fn(f"  {name}: {n} bytes, SHA-256 ok")
        _publish(snapshot, final, backup)
        published = True
    except OSError as exc:  # network (URLError, timeouts) and disk errors
        raise RuntimeError(f"{key}: the download failed ({exc}). Nothing was installed.") from None
    finally:
        # If the filesystem also refused rollback, preserve the previous snapshot for recovery.
        if tmp is not None and (published or not (tmp / "previous").exists()):
            shutil.rmtree(tmp, ignore_errors=True)
