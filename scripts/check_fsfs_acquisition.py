"""Compare one downloaded fsfs binary and both registry packages with explicit pins.

The inputs are local snapshots. Fetching the snapshots, testing native behavior
and qualifying a complete staged release are separate operations.
"""
import argparse
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tarfile
import tomllib

import check_fsfs_dsr_release as dsr


def read_record(directory, name):
    path = directory / name
    dsr.require(path.is_file() and not path.is_symlink(), "missing_record", name)
    # A whole GitHub release record can exceed the per-asset metadata limit.
    maximum = 1024 * 1024
    with path.open("rb") as source:
        contents = source.read(maximum + 1)
    dsr.require(len(contents) <= maximum, "oversized_record", name)
    data = json.loads(contents, object_pairs_hook=dsr.unique_object)
    dsr.require(isinstance(data, dict), "invalid_record", name)
    return data


def check_binary(directory, version, source, profile, target):
    version = dsr.version_and_source(version, source)
    stem = dsr.stems(version).get((profile, target))
    dsr.require(stem, "unsupported_variant", f"{profile} {target}")
    release = read_record(directory, "release.json")
    dsr.require(release.get("tag_name") == f"v{version}", "release_tag", version)
    assets = release.get("assets")
    if isinstance(assets, list):
        by_name = {}
        for asset in assets:
            name = asset.get("name") if isinstance(asset, dict) else None
            dsr.require(isinstance(name, str) and name not in by_name, "release_asset", stem)
            by_name[name] = asset.get("digest")
        assets = by_name
    dsr.require(isinstance(assets, dict), "release_assets", stem)
    metadata = directory / (stem + ".metadata.json")
    archive = directory / (stem + ".tar.xz")
    verifier = dsr.MinisignVerifier("minisign")
    digests = {}
    for payload in (metadata, archive):
        for path in (payload, payload.with_name(payload.name + ".minisig")):
            dsr.require(path.is_file() and not path.is_symlink(), "missing_asset", path.name)
            limit = dsr.MAX_BINARY_BYTES if path == archive else dsr.MAX_TEXT_BYTES
            dsr.require(0 < path.stat().st_size <= limit, "asset_size", path.name)
            digests[path.name] = dsr.digest_file(path)
            dsr.require(assets.get(path.name) == "sha256:" + digests[path.name],
                        "release_digest", path.name)
        verifier.verify(payload)
    binary = dsr.metadata(metadata, version, source, profile, target)
    dsr.archive_binary(archive, target, binary)
    dsr.require(all(dsr.digest_file(directory / name) == value for name, value in digests.items()),
                "artifacts_changed", stem)
    return dict(tag=f"v{version}", revision=source, profile=profile, target=target,
                binary_sha256=binary, asset_sha256=digests)


def check_package(directory, name, version, source, features=()):
    version = dsr.version_and_source(version, source)
    record = read_record(directory, name + "-index.json")
    dsr.require(record.get("name") == name and record.get("vers") == version
                and record.get("yanked") is False, "registry_version", name)
    prefix = f"{name}-{version}"
    path = directory / (prefix + ".crate")
    dsr.require(path.is_file() and not path.is_symlink(), "missing_package", path.name)
    dsr.require(0 < path.stat().st_size <= 64 * 1024**2, "package_size", path.name)
    checksum = dsr.digest_file(path)
    dsr.require(record.get("cksum") == checksum, "package_checksum", name)
    entries = {}
    with tarfile.open(path, "r|gz") as archive:
        total = 0
        for count, member in enumerate(archive, 1):
            total += member.size
            dsr.require(count <= 100_000 and 0 <= total <= 512 * 1024**2,
                        "package_size", path.name)
            if member.name not in (prefix + "/Cargo.toml", prefix + "/.cargo_vcs_info.json"):
                continue
            key = member.name.split("/")[1]
            dsr.require(key not in entries and member.isfile() and 0 < member.size <= dsr.MAX_TEXT_BYTES,
                        "package_member", member.name)
            with archive.extractfile(member) as stream:
                entries[key] = stream.read().decode("utf-8")
    dsr.require(len(entries) == 2, "missing_package_metadata", name)
    manifest = tomllib.loads(entries["Cargo.toml"])
    package = manifest.get("package")
    dsr.require(isinstance(package, dict) and package.get("name") == name
                and package.get("version") == version, "package_identity", name)
    vcs = json.loads(entries[".cargo_vcs_info.json"], object_pairs_hook=dsr.unique_object)
    git = vcs.get("git") if isinstance(vcs, dict) else None
    dsr.require(isinstance(git, dict) and git.get("sha1") == source and git.get("dirty", False) is False,
                "package_revision", name)
    available = manifest.get("features", {})
    dsr.require(isinstance(available, dict), "package_features", name)
    for feature in features:
        dsr.require(feature in available, "unavailable_feature", f"{name}/{feature}")
    if name == "frankensearch-fsfs":
        bins = manifest.get("bin")
        dsr.require(isinstance(bins, list) and any(isinstance(b, dict) and b.get("name") == "fsfs"
                    for b in bins), "missing_fsfs_binary", name)
    dsr.require(dsr.digest_file(path) == checksum, "artifacts_changed", path.name)
    return dict(name=name, version=version, revision=source, sha256=checksum, features=sorted(available))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    for channel in ("binary", "facade", "cli"):
        parser.add_argument("--" + channel, required=True, nargs=2, metavar=("VERSION", "REVISION"))
    parser.add_argument("--profile", required=True, choices=("default", "lite"))
    parser.add_argument("--target", required=True)
    parser.add_argument("--facade-feature", action="append", default=[])
    args = parser.parse_args()
    try:
        binary = check_binary(args.snapshot, *args.binary, args.profile, args.target)
        facade = check_package(args.snapshot, "frankensearch", *args.facade, args.facade_feature)
        cli = check_package(args.snapshot, "frankensearch-fsfs", *args.cli)
    except (dsr.ReleaseError, OSError, ValueError, EOFError, RecursionError, lzma.LZMAError,
            tarfile.TarError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(dict(binary=binary, facade=facade, cli=cli), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
