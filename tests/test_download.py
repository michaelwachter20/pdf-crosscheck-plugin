"""download.py: certificates checked against Windows' list, Windows' own curl when Python can't check a site, the
check never turned off, and a download that doesn't match its SHA-256 never kept. Nothing is downloaded here."""

import hashlib
import io
import ssl
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import download

URL = "https://models.example.com/model.onnx"
BODY = b"made-up model bytes"
SHA = hashlib.sha256(BODY).hexdigest()


def cert_error(*_args, **_kwargs):
    raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get "
                                                                "local issuer certificate"))


class Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DownloadTest(unittest.TestCase):
    def test_python_checks_against_windows_list(self):
        """The first try is Python's own, with the default context, which reads Windows' certificate store."""
        seen = {}

        def opened(request, timeout, context):
            seen["context"] = context
            return Answer(BODY)

        with tempfile.TemporaryDirectory() as folder, mock.patch("urllib.request.urlopen", opened):
            target = download.fetch(URL, Path(folder) / "m.onnx", SHA)
            self.assertEqual(target.read_bytes(), BODY)
            self.assertEqual(seen["context"].verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(seen["context"].check_hostname)
            self.assertEqual(list(Path(folder).iterdir()), [target], "no .part file left")

    def test_a_certificate_python_cant_check_goes_through_windows(self):
        """Windows' own curl (System32, Windows' TLS), https only, and never with the check off."""
        calls = []

        def curl(command, **_kwargs):
            calls.append(command)
            Path(command[command.index("--output") + 1]).write_bytes(BODY)
            return mock.Mock(returncode=0, stderr=b"")

        with tempfile.TemporaryDirectory() as folder, mock.patch("urllib.request.urlopen", cert_error), \
                mock.patch.object(download, "windows_curl", return_value=Path(r"C:\Windows\System32\curl.exe")), \
                mock.patch("subprocess.run", curl):
            said = []
            target = download.fetch(URL, Path(folder) / "m.onnx", SHA, say=said.append)
            self.assertEqual(target.read_bytes(), BODY)
        (command,) = calls
        self.assertTrue(command[0].lower().endswith(r"system32\curl.exe"))
        for off in ("-k", "--insecure", "--ssl-no-revoke", "--ssl-revoke-best-effort"):
            self.assertNotIn(off, command)
        self.assertIn("=https", command)
        self.assertIn("through Windows", " ".join(said))

    def test_only_a_certificate_failure_goes_through_windows(self):
        """A site that's down isn't tried again another way."""
        def down(*_args, **_kwargs):
            raise urllib.error.URLError(ConnectionRefusedError("refused"))

        with tempfile.TemporaryDirectory() as folder, mock.patch("urllib.request.urlopen", down), \
                mock.patch("subprocess.run") as run:
            with self.assertRaises(RuntimeError):
                download.fetch(URL, Path(folder) / "m.onnx", SHA)
            run.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_a_download_that_doesnt_match_is_not_kept(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("urllib.request.urlopen", lambda *a, **k: Answer(b"something else")):
            with self.assertRaises(RuntimeError) as caught:
                download.fetch(URL, Path(folder) / "m.onnx", SHA)
            self.assertIn("SHA-256", str(caught.exception))
            self.assertEqual(list(Path(folder).iterdir()), [], "neither the file nor its .part is left")

    def test_a_file_already_there_and_right_is_kept(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("urllib.request.urlopen") as opened:
            target = Path(folder) / "m.onnx"
            target.write_bytes(BODY)
            download.fetch(URL, target, SHA)
            opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
