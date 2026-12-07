#!/usr/bin/env python3
"""Download, verify (SHA-256), and extract the scan ensembles of arXiv:2607.00078."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "alexmininno/LB-Explorer"
DATASETS = ("Sol_Runs", "Sol_Runs_CP", "Sol_Runs_Extra", "Sol_Runs_TL")
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def load_checksums(checksum_file: Path) -> dict[str, str]:
    """Load filename -> sha256 mapping from SHA256SUMS.txt."""
    checksums: dict[str, str] = {}
    if not checksum_file.exists():
        return checksums
    for raw_line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            sha256_hex = parts[0].lower()
            filename = parts[-1].lstrip("*")
            checksums[Path(filename).name] = sha256_hex
    return checksums


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def build_asset_url(repo: str, tag: str, asset_name: str) -> str:
    """Construct the GitHub Releases download URL for an asset."""
    if tag == "latest":
        return f"https://github.com/{repo}/releases/latest/download/{asset_name}"
    return f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"


def download_file(url: str, dest: Path) -> None:
    """Stream-download a URL to dest with terminal progress reporting."""
    print(f"[*] Downloading {url}")
    req = urllib.request.Request(
        url, headers={"User-Agent": "LB-Explorer-Downloader/1.0"}
    )
    try:
        with urllib.request.urlopen(req) as resp, dest.open("wb") as out_f:
            total_header = resp.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else 0
            downloaded = 0
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    sys.stdout.write(
                        f"\r    {mb_done:7.1f} / {mb_tot:7.1f} MiB ({pct:5.1f}%)"
                    )
                    sys.stdout.flush()
            if total > 0:
                sys.stdout.write("\n")
    except urllib.error.HTTPError as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(
            f"HTTP {exc.code} while downloading {url}. "
            "Ensure the GitHub Release assets have been published or pass --tag <tag>."
        ) from exc
    except urllib.error.URLError as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Network error while downloading {url}: {exc}") from exc


def safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a .tar.gz archive into target_dir preventing path traversal."""
    resolved_root = target_dir.resolve()
    print(f"[*] Extracting {archive_path.name} into {target_dir} ...")
    with tarfile.open(archive_path, mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            member_dest = (resolved_root / member.name).resolve()
            if (
                resolved_root not in member_dest.parents
                and member_dest != resolved_root
            ):
                raise RuntimeError(
                    f"Blocked unsafe tar path outside target directory: {member.name}"
                )
            if member.issym() or member.islnk():
                raise RuntimeError(
                    f"Blocked unexpected link inside archive: {member.name}"
                )
        tar.extractall(path=resolved_root, members=members)


def verify_archive(archive_path: Path, expected_sha256: str | None) -> None:
    """Verify SHA-256 digest of archive_path against expected_sha256."""
    actual = compute_sha256(archive_path)
    if expected_sha256 is None:
        print(f"    [!] No reference checksum in SHA256SUMS.txt; computed {actual}")
        return
    if actual != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {archive_path.name}:\n"
            f"  expected: {expected_sha256}\n"
            f"  actual:   {actual}"
        )
    print(f"    [+] SHA-256 verified ({actual[:16]}...)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Download, verify, and extract the four scan-result archives "
            "(Sol_Runs, Sol_Runs_CP, Sol_Runs_Extra, Sol_Runs_TL) for arXiv:2607.00078."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Subset of datasets to download/extract (default: all four).",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=DEFAULT_REPO,
        help=f"GitHub owner/repo hosting the release assets (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="latest",
        help="GitHub Release tag to download from, or 'latest' (default: latest).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir,
        help=f"Directory into which datasets are extracted (default: {script_dir}).",
    )
    parser.add_argument(
        "--local-archives-dir",
        type=Path,
        default=None,
        help="Optional local directory containing already-downloaded *.tar.gz archives.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA-256 checksums of archives in --local-archives-dir (or --output-dir) without extracting.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep downloaded .tar.gz files on disk after extraction.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing extracted dataset folders.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    checksums = load_checksums(script_dir / "SHA256SUMS.txt")
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        asset_name = f"{ds}.tar.gz"
        expected_hash = checksums.get(asset_name)
        extracted_dir = out_dir / ds

        if args.verify_only:
            search_dir = args.local_archives_dir if args.local_archives_dir else out_dir
            archive_path = search_dir / asset_name
            if not archive_path.exists():
                print(f"[!] Missing archive: {archive_path}", file=sys.stderr)
                return 1
            print(f"[*] Verifying {archive_path} ...")
            verify_archive(archive_path, expected_hash)
            continue

        if extracted_dir.exists() and not args.force:
            print(
                f"[*] {extracted_dir} already exists (pass --force to overwrite); skipping."
            )
            continue

        cleanup_after = False
        if args.local_archives_dir is not None:
            archive_path = args.local_archives_dir / asset_name
            if not archive_path.exists():
                print(f"[!] Local archive not found: {archive_path}", file=sys.stderr)
                return 1
        else:
            archive_path = out_dir / asset_name
            url = build_asset_url(args.repo, args.tag, asset_name)
            download_file(url, archive_path)
            cleanup_after = not args.keep_archives

        verify_archive(archive_path, expected_hash)
        if extracted_dir.exists() and args.force:
            shutil.rmtree(extracted_dir)
        safe_extract_tar(archive_path, out_dir)

        if cleanup_after and archive_path.exists():
            archive_path.unlink()

    print("[+] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
