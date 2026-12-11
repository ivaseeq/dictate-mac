"""Remove absolute Python source locations and check the release for local data."""
import marshal
import os
from pathlib import Path
import shutil
import sys
from types import CodeType
from zipfile import ZipFile


BUILD_ROOTS = [Path.cwd()]
if os.environ.get("GITHUB_ACTIONS") == "true":
    # Wheel binaries can contain their own public /Users/runner debug paths.
    BUILD_ROOTS.append(Path(os.environ["RUNNER_TEMP"]))
else:
    BUILD_ROOTS.append(Path.home())


def portable_code(code, *, build_config):
    filename = code.co_filename
    if filename.startswith(("/", "\\")):
        filename = f"<bundled>/{filename.rsplit('/', 1)[-1]}"

    def normalize(value):
        if isinstance(value, CodeType):
            return portable_code(value, build_config=build_config)
        if isinstance(value, tuple):
            return tuple(normalize(item) for item in value)
        if build_config and isinstance(value, str):
            # CPython retains its original compiler command and build flags
            # in this module. The packaged app uses prebuilt extensions.
            for root in BUILD_ROOTS:
                value = value.replace(str(root) + "/", "<build-host>/")
        return value

    return code.replace(co_filename=filename, co_consts=normalize(code.co_consts))


def portable_pyc(name, data):
    code = marshal.loads(data[16:])
    build_config = Path(name).name.startswith("_sysconfigdata_")
    return data[:16] + marshal.dumps(portable_code(code, build_config=build_config))


def audit(name, data):
    path = Path(name)
    if path.name in {".env", "config.json", "last-recording.wav"} or path.suffix.lower() in {
        ".wav", ".aiff", ".aif", ".m4a", ".mp3", ".flac", ".ogg", ".log", ".safetensors",
    }:
        raise SystemExit(f"Unexpected release content: {name}")
    for root in BUILD_ROOTS:
        if os.fsencode(root) + b"/" in data:
            raise SystemExit(f"Build host path found in {name}")
    return data


def rewrite_zip(path):
    staging = path.with_suffix(".tmp")
    with ZipFile(path) as source, ZipFile(staging, "w") as destination:
        for info in source.infolist():
            data = source.read(info)
            if info.filename.endswith(".pyc"):
                data = portable_pyc(info.filename, data)
            destination.writestr(info, audit(info.filename, data))
    shutil.move(staging, path)


bundle = Path(sys.argv[1]).resolve()
for path in bundle.rglob("*"):
    if path.is_symlink():
        if not path.resolve().is_relative_to(bundle):
            raise SystemExit(f"Bundle contains external symlink: {path.relative_to(bundle)}")
    elif path.is_file():
        if path.name == "python313.zip":
            rewrite_zip(path)
        else:
            data = path.read_bytes()
            if path.suffix == ".pyc":
                data = portable_pyc(path, data)
                path.write_bytes(data)
            audit(str(path.relative_to(bundle)), data)
