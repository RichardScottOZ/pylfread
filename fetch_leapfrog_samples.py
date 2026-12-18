#!/usr/bin/env python3
"""
fetch_leapfrog_samples.py — Discover and download public Leapfrog sample datasets
from the U.S. DOE OpenEI Geothermal Data Repository (GDR) DCAT catalog.

Examples:
  # Dry run: list candidate Leapfrog files and check remote sizes
  python fetch_leapfrog_samples.py

  # Download Leapfrog files under 150 MB into leapfrog_samples/
  python fetch_leapfrog_samples.py --download --max-mb 150

  # Include paired .omf / .dxf / .csv exports for coordinate hunting
  python fetch_leapfrog_samples.py --include-paired --download --max-mb 150
"""

import argparse
from pathlib import Path
from urllib.parse import unquote, urlparse
import requests

GDR_CATALOG_URL = "https://gdr.openei.org/data.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (Leapfrog-RE-Toolkit)"}

LF_KEYWORDS = (
    "leapfrog", "leafrog", ".lfview", ".lfvi", ".lfproj", ".aproj",
    ".msh", ".ara", ".lfm", ".pl3", "earth_model",
)
PAIRED_EXTS = (".omf", ".dxf", ".csv", ".zip")
LF_DIRECT_EXTS = (".lfview", ".lfvi", ".lfproj", ".aproj", ".msh", ".ara", ".lfm", ".pl3")


def _filename_from_url(url: str) -> str:
    return unquote(Path(urlparse(url).path).name)


def discover_gdr_candidates(include_paired: bool = False) -> list[dict]:
    r = requests.get(GDR_CATALOG_URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    datasets = r.json().get("dataset", [])

    candidates = []
    seen_urls = set()
    for ds in datasets:
        meta_text = " ".join([
            ds.get("title", ""),
            ds.get("description", ""),
            " ".join(ds.get("keyword", []) or []),
        ]).lower()
        dist_blob = " ".join(
            (d.get("title", "") + " " + (d.get("downloadURL") or "") + " " + (d.get("description") or ""))
            for d in (ds.get("distribution", []) or [])
        ).lower()
        if not any(k in meta_text or k in dist_blob for k in ("leapfrog", "leafrog", ".lfview", ".aproj", ".lfproj")):
            continue

        sub_id = ds.get("identifier", "").rstrip("/").split("/")[-1]
        ds_title = ds.get("title", "")

        for dist in ds.get("distribution", []) or []:
            url = dist.get("downloadURL") or ""
            if not url or url in seen_urls or "gdr.openei.org/files/" not in url:
                continue
            fname = _filename_from_url(url)
            low = (fname + " " + dist.get("title", "") + " " + (dist.get("description", "") or "")).lower()

            is_lf = (
                any(fname.lower().endswith(ext) for ext in LF_DIRECT_EXTS)
                or (fname.lower().endswith(".zip") and any(k in low for k in ("leapfrog", "leafrog", "lfview", "aproj", "earth model")))
            )
            is_paired = include_paired and (
                any(fname.lower().endswith(ext) for ext in (".omf", ".dxf", ".csv"))
                or (fname.lower().endswith(".zip") and any(k in low for k in ("vertices", "stratigraphy", "fault", "additional_files", "boreholes", "surface")))
            )
            if not (is_lf or is_paired):
                continue

            seen_urls.add(url)
            candidates.append({
                "submission": sub_id,
                "dataset": ds_title,
                "filename": fname,
                "kind": "leapfrog" if is_lf else "paired",
                "url": url,
            })

    return candidates


def probe_size_bytes(url: str) -> int | None:
    try:
        r = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=15)
        if r.status_code == 200 and "Content-Length" in r.headers:
            return int(r.headers["Content-Length"])
    except requests.RequestException:
        pass
    return None


def download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers=HEADERS, stream=True, timeout=120)
    r.raise_for_status()
    total = 0
    with dest.open("wb") as f:
        for chunk in r.iter_content(chunk_size=256 * 1024):
            f.write(chunk)
            total += len(chunk)
    return total


def main() -> None:
    p = argparse.ArgumentParser(description="Discover and download public Leapfrog sample datasets from DOE OpenEI GDR")
    p.add_argument("--out", type=Path, default=Path("leapfrog_samples"), help="Download directory")
    p.add_argument("--max-mb", type=float, default=150.0, help="Maximum single file size in MB to download")
    p.add_argument("--include-paired", action="store_true", help="Also include paired .omf / .dxf / .csv reference files")
    p.add_argument("--download", action="store_true", help="Actually download matching files (otherwise dry run)")
    args = p.parse_args()

    print(f"Querying {GDR_CATALOG_URL} ...")
    candidates = discover_gdr_candidates(include_paired=args.include_paired)
    print(f"Found {len(candidates)} candidate file(s). Probing remote sizes...\n")

    to_download = []
    for c in candidates:
        sz = probe_size_bytes(c["url"])
        c["size"] = sz
        sz_str = f"{sz / 1e6:8.2f} MB" if sz is not None else "    ? MB"
        flag = "OK" if (sz is not None and sz <= args.max_mb * 1e6) else "OVER"
        print(f"  [{c['kind']:8s}] [{flag:4s}] {sz_str} | GDR-{c['submission']:4s} | {c['filename']}")
        if flag == "OK":
            to_download.append(c)

    if not args.download:
        print(f"\nDry run complete. {len(to_download)} file(s) <= {args.max_mb:.0f} MB. Pass --download to fetch.")
        return

    print(f"\nDownloading {len(to_download)} file(s) into {args.out} ...")
    for c in to_download:
        dest = args.out / c["filename"]
        if dest.exists() and c["size"] is not None and dest.stat().st_size == c["size"]:
            print(f"  [SKIP] Already downloaded: {dest.name}")
            continue
        print(f"  [GET ] {c['filename']} ({c['size']/1e6:.2f} MB) ...")
        n = download_file(c["url"], dest)
        print(f"         saved {n:,} bytes -> {dest}")


if __name__ == "__main__":
    main()
