"""Downloading a file for the installer, with the certificate always checked, against Windows' own list of trusted
certificate authorities.

Why not the libraries' own downloaders: `requests` (RapidOCR's model downloader, Hugging Face's) checks a site
against `certifi`, a fixed list of authorities shipped inside the Python package. On a company computer whose
network inspects HTTPS, or for a site whose authority isn't on that list (RapidOCR's models on modelscope.cn, here),
that check fails with CERTIFICATE_VERIFY_FAILED, though Windows and its browsers trust the site. Python's own
`ssl.create_default_context()` reads Windows' certificate store, so it trusts what Windows trusts. When even that
fails (Windows completes a chain from a missing intermediate certificate it fetches itself, which Python can't),
Windows' own `curl.exe` (Schannel, Windows' TLS) downloads it. The check is never turned off: a download either
passes Windows' own check or doesn't happen.

Standard library only: it runs in every Python of the plug-in.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "pdf-crosscheck-plugin"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CHUNK = 1 << 20


def windows_curl() -> Path | None:
    """Windows' own curl.exe (System32, Windows 10 1803 and later), which checks certificates with Windows' TLS. Not
    one found on PATH: Git's curl has its own certificate list, the same problem again."""
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
    return system if system.is_file() else None


def _cert_failure(error: BaseException) -> bool:
    """Whether a download failed on the certificate check (and Windows' own TLS might still pass it)."""
    reason = getattr(error, "reason", error)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(error)


def get(url: str, timeout: int = 120) -> bytes:
    """A small download (a release list, a zip) whole, in memory."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context()) as answer:
            return answer.read()
    except (urllib.error.URLError, ssl.SSLError) as error:
        curl = windows_curl()
        if not (curl and _cert_failure(error)):
            raise
        done = subprocess.run([str(curl), "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                               "--user-agent", USER_AGENT, "--max-time", str(timeout * 10), url],
                              capture_output=True, timeout=timeout * 10 + 30, creationflags=NO_WINDOW)
        if done.returncode != 0:
            raise RuntimeError(f"couldn't download {url}: {done.stderr.decode(errors='replace').strip()[:200]}") \
                from error
        return done.stdout


def fetch(url: str, target: Path, sha256: str = "", say=None, timeout: int = 120) -> Path:
    """Download `url` to `target`, through a `.part` file beside it that takes its place only once it's whole and
    (when `sha256` is given) its SHA-256 matches. A file already there with the right SHA-256 is kept as it is.
    Raises RuntimeError when the download fails or doesn't match: nothing is left at `target` then."""
    target = Path(target)
    if target.is_file() and sha256 and _sha256(target) == sha256.lower():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context()) as answer, \
                    open(part, "wb") as out:
                shutil.copyfileobj(answer, out, CHUNK)
        except (urllib.error.URLError, ssl.SSLError) as error:
            curl = windows_curl()
            if not (curl and _cert_failure(error)):
                raise RuntimeError(f"couldn't download {url}: {error}") from error
            if say:
                say("    Python can't check this site's certificate; downloading through Windows instead")
            done = subprocess.run([str(curl), "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                                   "--user-agent", USER_AGENT, "--output", str(part), url],
                                  capture_output=True, timeout=3600, creationflags=NO_WINDOW)
            if done.returncode != 0:
                raise RuntimeError(f"couldn't download {url}: "
                                   f"{done.stderr.decode(errors='replace').strip()[:200]}") from error
        if sha256 and _sha256(part) != sha256.lower():
            raise RuntimeError(f"the download of {target.name} doesn't match its published SHA-256: not kept")
        os.replace(part, target)
        return target
    finally:
        part.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()
