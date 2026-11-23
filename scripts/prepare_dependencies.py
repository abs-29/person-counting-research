"""Download pinned browser runtime and optional official GitHub CLI locally."""
import argparse
import base64
import hashlib
import io
import json
import tarfile
import urllib.request
import zipfile
import importlib.metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "person-counting-research"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def browser_runtime():
    version = "1.20.1"
    package = json.loads(download(f"https://registry.npmjs.org/onnxruntime-web/{version}"))
    data = download(package["dist"]["tarball"])
    algorithm, expected = package["dist"]["integrity"].split("-", 1)
    assert algorithm == "sha512"
    assert base64.b64encode(hashlib.sha512(data).digest()).decode() == expected
    names = ["dist/ort.wasm.min.js", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm"]
    folder = ROOT / "public/vendor"
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for name in names:
            content = archive.extractfile("package/" + name).read()
            (folder / Path(name).name).write_bytes(content)
    distribution = importlib.metadata.distribution('onnxruntime')
    assert distribution.version == version
    for license_name in ['LICENSE', 'ThirdPartyNotices.txt']:
        original = distribution.locate_file('onnxruntime/' + license_name)
        (folder / license_name).write_bytes(original.read_bytes())
    (folder / "version.json").write_text(json.dumps({"package": "onnxruntime-web", "version": version, "npm_integrity": package["dist"]["integrity"]}, indent=2))
    print({"runtime": version, "integrity": "PASS"}, flush=True)


def github_cli():
    release = json.loads(download("https://api.github.com/repos/cli/cli/releases/latest"))
    archive = next(asset for asset in release["assets"] if asset["name"].endswith("windows_amd64.zip"))
    checksum_asset = next(asset for asset in release["assets"] if asset["name"].endswith("checksums.txt"))
    checksums = download(checksum_asset["browser_download_url"]).decode()
    expected = next(line.split()[0] for line in checksums.splitlines() if line.split()[-1] == archive["name"])
    data = download(archive["browser_download_url"])
    assert hashlib.sha256(data).hexdigest() == expected
    folder = ROOT / "tools/github-cli"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        executable = next(name for name in package.namelist() if name.endswith("/gh.exe"))
        (folder / "gh.exe").write_bytes(package.read(executable))
    print({"github_cli": release["tag_name"], "checksum": "PASS", "path": str(folder / "gh.exe")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-cli", action="store_true")
    args = parser.parse_args()
    browser_runtime()
    if args.github_cli:
        github_cli()
