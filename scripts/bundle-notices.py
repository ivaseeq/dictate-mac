"""Preserve wheel notices and the pinned upstream runtime notices in the bundle."""
from ctypes import CDLL, c_char_p
from hashlib import sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import re
import shutil
import sys
import tomllib
from urllib.request import urlopen


def fetch(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


app, lock = (Path(arg) for arg in sys.argv[1:])
out = app / "Contents" / "Resources" / "ThirdPartyNotices"
out.mkdir()
shutil.copyfile("LICENSE", out / "DictateMac-MIT.txt")
locked = {p["name"]: p for p in tomllib.loads(lock.read_text())["package"]}
inventory = []
required = {"certifi", "gigaam-multilingual-mlx", "mlx", "mlx-metal", "mlx-whisper", "numpy", "onnx-asr",
            "onnxruntime", "pyobjc-core", "rumps", "silero-vad", "sounddevice"}
seen = set()
for dist in sorted(distributions(), key=lambda dist: dist.metadata["Name"].lower()):
    name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
    if name not in locked or name == "dictate-mac":
        continue
    folder = out / f"{name}-{dist.version}"
    files = []
    for file in dist.files or ():
        path = Path(file)
        base = path.name.lower()
        if ".." in path.parts or path.is_absolute() or path.suffix in (".py", ".pyc"):
            continue
        if not base.startswith(("license", "copying", "notice", "copyright", "authors", "thirdpartynotices", "third_party")):
            continue
        original = Path(dist.locate_file(file))
        if original.is_file():
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            files.append(str(path))
    if name == "mlx-whisper" and dist.version == "0.4.3" and not files:
        # The 0.4.3 wheel omits the MIT notice from its source tree.
        ref = "c1af8c46bd4c4704cff1561736a634cee38efc6c"
        url = f"https://raw.githubusercontent.com/ml-explore/mlx-examples/{ref}/LICENSE"
        notice = fetch(url)
        if sha256(notice).hexdigest() != "ccfab7ccb2ea306f71531c8ca77bb55507606cd90768b1e32b8b52ab5b48cf01":
            raise SystemExit("mlx-whisper upstream license checksum mismatch")
        folder.mkdir(exist_ok=True)
        (folder / "LICENSE").write_bytes(notice)
        (folder / "SOURCE.txt").write_text(f"https://github.com/ml-explore/mlx-examples/tree/{ref}/whisper\n")
        files.append("LICENSE")
    license_expression = dist.metadata.get("License-Expression") or dist.metadata.get("License")
    inventory.append({"distribution": name, "version": dist.version,
                      "license": license_expression or "See upstream distribution",
                      "notices": sorted(files), "source": f"https://pypi.org/project/{name}/{dist.version}/#files"})
    if name == "certifi":
        source = locked[name]["sdist"]
        certifi_source = fetch(source["url"])
        if sha256(certifi_source).hexdigest() != source["hash"].removeprefix("sha256:"):
            raise SystemExit("certifi corresponding source checksum mismatch")
        folder.mkdir(exist_ok=True)
        (folder / "corresponding-source.tar.gz").write_bytes(certifi_source)
        (folder / "SOURCE.txt").write_text("MPL-2.0 corresponding source for bundled certifi\n" + source["url"] + "\n")
    if files:
        seen.add(name)
missing = required - seen
if missing:
    raise SystemExit("Missing required notices: " + ", ".join(sorted(missing)))

runtime = out / f"CPython-{sys.version.split()[0]}"
runtime.mkdir()
root = Path(sys.base_prefix)
shutil.copyfile(root / "lib/python3.13/LICENSE.txt", runtime / "CPython-LICENSE.txt")
build = (root / "BUILD").read_text().strip()
if not re.fullmatch(r"[0-9]{8}", build):
    raise SystemExit("Unrecognized python-build-standalone release")
base = f"https://raw.githubusercontent.com/astral-sh/python-build-standalone/{build}/"
for component in ("bzip2", "expat", "libedit", "libffi", "liblzma", "mpdecimal",
                  "ncurses", "openssl-3", "sqlite", "tcl", "zlib", "zlib-ng", "zstd"):
    filename = f"LICENSE.{component}.txt"
    (runtime / filename).write_bytes(fetch(base + filename))
(runtime / "SOURCE.txt").write_text(f"Python standalone build: https://github.com/astral-sh/python-build-standalone/releases/tag/{build}\n")
portaudio_lib, = (app / "Contents").rglob("libportaudio.dylib")
get_version = CDLL(str(portaudio_lib.resolve())).Pa_GetVersionText
get_version.restype = c_char_p
portaudio_version = get_version().decode()
match = re.search(r"PortAudio V(\d+\.\d+\.\d+)", portaudio_version)
if not match:
    raise SystemExit("Unrecognized bundled PortAudio version")
portaudio = out / f"PortAudio-{match[1]}"
portaudio.mkdir()
source = f"https://github.com/PortAudio/portaudio/tree/v{match[1]}"
(portaudio / "SOURCE.txt").write_text(source + "\n")
(portaudio / "LICENSE.txt").write_bytes(fetch(f"https://raw.githubusercontent.com/PortAudio/portaudio/v{match[1]}/LICENSE.txt"))
(out / "python-distributions.json").write_text(json.dumps(inventory, indent=2) + "\n")
