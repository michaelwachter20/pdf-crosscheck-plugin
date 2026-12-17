"""Looking for updates of the engines that are installed (`install --updates`, the "Look for updates" box on the
Install PDF engines page): each one's installed version beside the newest its source publishes.

It only asks: the projects' own places say which versions there are (pypi.org for the Python packages, the Poppler
for Windows releases and Tesseract's own (the newest with a Windows installer) on GitHub, Eclipse Temurin for Java, npm for the Node engines).
Nothing is downloaded or installed, and nothing is asked unless the box is ticked.

A Python package is compared with the newest release the plug-in allows (requirements/*.txt: "ocrmypdf>=16,<18"),
and a newer one past that is named too: it's left out on purpose until the plug-in is tried with it. An update
changes the engine's version, which its kept readings are filed under (runner.py), so after one every PDF is read
again by that engine the next time.
"""

from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import install, places, programs
from .engines import ROOT

RELEASE = re.compile(r"^(\d+!)?\d+(\.\d+)*$")    # a final release ("4!10.0.28000.2957" too): no "rc1", ".dev0"
REQUIREMENT = re.compile(r"^([A-Za-z0-9_.-]+)(\[[^\]]*\])?\s*(.*)$")
# Tesseract's Windows installer is published with Tesseract's own releases since 5.5 (UB Mannheim, who build it, stopped
# at 5.4.0 on their own repository), and not with every release: the newest that has one is the one to get.
TESSERACT_API = "https://api.github.com/repos/tesseract-ocr/tesseract/releases?per_page=20"
WINDOWS_SETUP = re.compile(r"^tesseract-ocr-w64-setup-v?([\d.]+)\.exe$")


def newest_windows_tesseract(releases: list[dict]) -> str:
    """The version of the newest Windows installer among Tesseract's releases (GitHub's list), named as the installed
    program says it ("5.5.3.20260724"); "" when none has one.

    >>> newest_windows_tesseract([{"tag_name": "5.5.5", "assets": []},
    ...     {"tag_name": "5.5.3", "assets": [{"name": "tesseract-ocr-w64-setup-5.5.3.20260724.exe"}]},
    ...     {"tag_name": "5.6.0-rc1", "prerelease": True, "assets": [{"name": "tesseract-ocr-w64-setup-5.6.0.exe"}]}])
    '5.5.3.20260724'
    """
    found = [m.group(1) for r in releases if not r.get("prerelease") and not r.get("draft")
             for a in r.get("assets", ()) if (m := WINDOWS_SETUP.match(a.get("name", "")))]
    return max(found, key=lambda v: [int(p) for p in v.split(".") if p.isdigit()], default="")
NPM = "https://registry.npmjs.org/{name}/latest"
PYPI = "https://pypi.org/pypi/{name}/json"
JAVA_MAJOR = 21          # the Java install.py gets (install.JAVA_API)


@dataclass
class Update:
    name: str
    installed: str          # "" when it isn't installed or couldn't say
    newest: str             # the newest allowed; "" when its source couldn't be asked
    beyond: str = ""        # a newer release the plug-in doesn't allow yet
    problem: str = ""

    @property
    def due(self) -> bool:
        return bool(self.installed and self.newest and version_key(self.newest) > version_key(self.installed))


def version_key(version: str) -> tuple[int, ...]:
    """A version's numbers, for comparing ("v5.4.0.20240606" and "26.09.0-0" too), its epoch first: "4!10.0.28000"
    (WinRT's Windows packages) comes after every version without one, as pip has it.

    >>> version_key("1.28.2") < version_key("1.29") < version_key("2.0.0"), version_key("v25.07.0-0")
    (True, (0, 25, 7, 0, 0))
    >>> version_key("3.2.1") < version_key("4!10") < version_key("4!10.0.28000.2957") < version_key("4!11")
    True
    """
    epoch, bang, rest = version.partition("!")
    if not bang or not epoch.strip().isdigit():
        epoch, rest = "0", version
    return (int(epoch), *(int(n) for n in re.findall(r"\d+", rest)))


def allowed(version: str, spec: str) -> bool:
    """Whether `version` meets a requirement's ">=16,<18" (the operators requirements/*.txt use).

    >>> [allowed(v, ">=16,<18") for v in ("15.1", "16.0.0", "17.9", "18.0")], allowed("13.0.0", "")
    ([False, True, True, False], True)
    >>> [allowed(v, ">=4!10,<4!11") for v in ("3.2.1", "4!10.0.28000.2957", "4!11.0.1")]
    [False, True, False]
    """
    key = version_key(version)
    for part in filter(None, (p.strip() for p in spec.split(","))):
        op, bound = re.match(r"(>=|<=|==|!=|<|>)\s*(.+)", part).groups()
        other = version_key(bound)
        if not {">=": key >= other, "<=": key <= other, "<": key < other, ">": key > other,
                "==": key == other, "!=": key != other}[op]:
            return False
    return True


def requirements(path: Path) -> list[tuple[str, str]]:
    """(name, spec) of each package a requirements file lists."""
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _extras, spec = REQUIREMENT.match(line).groups()
            found.append((name, spec.strip()))
    return found


def installed_versions(python: Path, names: list[str]) -> dict[str, str]:
    """The versions of `names` installed in the engines' Python `python` (absent: not installed)."""
    code = ("import importlib.metadata as m, json, sys\nfound = {}\nfor name in sys.argv[1:]:\n    try:\n"
            "        found[name] = m.version(name)\n    except m.PackageNotFoundError:\n        pass\nprint(json.dumps(found))")
    try:
        done = subprocess.run([str(python), "-c", code, *names], capture_output=True, text=True, timeout=120,
                              creationflags=install.NO_WINDOW)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}


def pypi_releases(name: str) -> list[str]:
    """The final releases of a package on pypi.org that aren't withdrawn (yanked), oldest first."""
    releases = json.loads(install._get(PYPI.format(name=name)))["releases"]
    out = [v for v, files in releases.items() if RELEASE.match(v) and files and not all(f.get("yanked") for f in files)]
    return sorted(out, key=version_key)


def python_updates(folder: str, requirement_file: str) -> list[Update]:
    python = places.python_in(folder)
    if not python.is_file():
        return []
    wanted = requirements(ROOT / "requirements" / requirement_file)
    have = installed_versions(python, [name for name, _spec in wanted])

    def one(item: tuple[str, str]) -> Update:
        name, spec = item
        update = Update(name, have.get(name, ""), "")
        if not update.installed:
            return update           # not here: nothing to update (the install list says it's missing)
        try:
            releases = pypi_releases(name)
        except Exception as error:  # noqa: BLE001 - one package that can't be asked doesn't stop the others
            update.problem = f"pypi.org couldn't be asked ({type(error).__name__})"
            return update
        fitting = [v for v in releases if allowed(v, spec)]
        update.newest = fitting[-1] if fitting else ""
        if releases and (not fitting or version_key(releases[-1]) > version_key(fitting[-1])):
            update.beyond = releases[-1]
        return update

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(one, wanted))


def _said(command: list[str], pattern: str) -> str:
    """The version a program prints (`pattern`'s first group), or "" when it can't say."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, creationflags=install.NO_WINDOW,
                              encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = re.search(pattern, done.stdout + done.stderr)
    return found.group(1) if found else ""


def program_updates() -> list[Update]:
    """Poppler, Java, Tesseract and the Node engines: those installed, against their newest release."""
    found = []

    def ask(name: str, installed: str, newest) -> None:
        if not installed:
            return
        update = Update(name, installed, "")
        try:
            update.newest = newest()
        except Exception as error:  # noqa: BLE001
            update.problem = f"its source couldn't be asked ({type(error).__name__})"
        found.append(update)

    pdftotext = programs.find("pdftotext")
    if pdftotext:
        ask("Poppler", _said([str(pdftotext), "-v"], r"version ([\d.]+)"),
            # Its releases are tagged "v25.07.0-0": the build number isn't Poppler's version.
            lambda: json.loads(install._get(install.POPPLER_API))["tag_name"].lstrip("v").split("-")[0])
    java = programs.find("java")
    if java:
        version = _said([str(java), "-version"], r'version "([\d.+_]+)"')
        if version and version_key(version)[1:2] != (JAVA_MAJOR,):
            # Another Java the computer has (Tabula uses the first it finds): not one the plug-in installs or updates.
            found.append(Update("Java", version, "", problem=f"not the Java {JAVA_MAJOR} the plug-in installs (Tabula "
                                                             "uses it)"))
        else:
            ask(f"Java {JAVA_MAJOR} (Temurin)", version,
                lambda: json.loads(install._get(install.JAVA_API))[0]["version"]["semver"].split("+")[0])
    tesseract = programs.find("tesseract")
    if tesseract:
        ask("Tesseract", _said([str(tesseract), "--version"], r"tesseract v?([\d.]+)"),
            lambda: newest_windows_tesseract(json.loads(install._get(TESSERACT_API))))
    base = programs.tools_folder() / "node" / "node_modules"
    for pinned in install.NODE_PACKAGES:
        name = pinned.rsplit("@", 1)[0]
        package = base / name / "package.json"
        if package.is_file():
            ask(name, json.loads(package.read_text(encoding="utf-8"))["version"],
                lambda name=name: json.loads(install._get(NPM.format(name=name)))["version"])
    return found


def report(say=print) -> int:
    """Say what has an update. Returns how many do."""
    say("")
    say("UPDATES (asked pypi.org, GitHub, Eclipse Temurin and npm; nothing was downloaded)")
    groups = [("Light engines", python_updates(places.LIGHT, "engines.txt")),
              ("PyTorch engines", python_updates(places.TORCH, "torch.txt")),
              ("Programs", program_updates())]
    due = 0
    for title, updates in groups:
        if not updates:
            continue
        say(f"  {title}:")
        for u in sorted(updates, key=lambda u: (not u.due, u.name.lower())):
            if u.problem:
                say(f"    ? {u.name} {u.installed}: {u.problem}")
            elif not u.installed:
                say(f"    x {u.name}: not installed")
            elif u.due:
                due += 1
                say(f"    ^ {u.name} {u.installed} -> {u.newest}")
            else:
                say(f"      {u.name} {u.installed}: up to date")
            if u.beyond and u.installed:
                say(f"        ({u.beyond} is out, past what the plug-in allows yet)")
    if due:
        say("")
        say(f"{due} update{'s' if due != 1 else ''}. Nothing was installed. An engine that's updated reads every")
        say("PDF again the next time: its kept readings are filed under its version.")
    else:
        say("")
        say("Everything installed is up to date (within what the plug-in allows).")
    return due
