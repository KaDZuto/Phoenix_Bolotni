#!/usr/bin/env python3
"""Collect individual audio files from Commons' Russia-recorded bird category.

Every clip gets its own metadata/licence sidecar. This produces a seed set only;
it does not imply that class balance or enough independent recordings exist.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "PhoenixBolotniCoursework/1.0 (open educational bird-acoustics research)"
ALLOWED_SUFFIXES = {".wav", ".ogg", ".oga", ".mp3", ".flac", ".opus"}


def api_get(params: dict[str, str]) -> dict[str, Any]:
    request = Request(f"{API}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def plain(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", html.unescape(value or ""))
    return re.sub(r"\s+", " ", value).strip()


def query_category() -> list[str]:
    data = api_get({
        "action": "query", "format": "json", "list": "categorymembers",
        "cmtitle": "Category:Sounds_of_birds_recorded_in_Russia", "cmlimit": "500",
    })
    return [row["title"] for row in data.get("query", {}).get("categorymembers", [])]


def get_file_info(titles: list[str]) -> list[dict[str, Any]]:
    # API title request limits are kept small to be polite and avoid 414 URLs.
    rows: list[dict[str, Any]] = []
    for start in range(0, len(titles), 8):
        batch = titles[start:start + 8]
        data = api_get({
            "action": "query", "format": "json", "titles": "|".join(batch),
            "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": "1",
        })
        for page in data.get("query", {}).get("pages", {}).values():
            info = page.get("imageinfo", [{}])[0]
            meta = info.get("extmetadata", {})
            rows.append({
                "title": page["title"],
                "url": info.get("url"),
                "description_url": info.get("descriptionurl"),
                "license": plain(meta.get("LicenseShortName", {}).get("value", "")),
                "artist": plain(meta.get("Artist", {}).get("value", "")),
                "description": plain(meta.get("ImageDescription", {}).get("value", "")),
                "credit": plain(meta.get("Credit", {}).get("value", "")),
                "usage_terms": plain(meta.get("UsageTerms", {}).get("value", "")),
            })
        if start + 8 < len(titles):
            time.sleep(2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="dataset_commons_russia")
    parser.add_argument("--max-files", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dest = Path(args.data_dir)
    titles = query_category()
    infos = get_file_info(titles[:args.max_files])
    manifest: list[dict[str, Any]] = []
    for index, item in enumerate(infos):
        suffix = Path(item["url"].split("?", 1)[0]).suffix.lower() if item.get("url") else ""
        if not item.get("url") or suffix not in ALLOWED_SUFFIXES:
            continue
        record = {**item, "filename": f"commons_{index:04d}{suffix}", "category": "Sounds of birds recorded in Russia"}
        manifest.append(record)
        print(f"{record['filename']} | {record['license']} | {record['title']} | {record['description_url']}")
        if not args.dry_run:
            request = Request(item["url"], headers={"User-Agent": USER_AGENT})
            dest.mkdir(parents=True, exist_ok=True)
            with urlopen(request, timeout=60) as response, (dest / record["filename"]).open("wb") as output:
                output.write(response.read())
            (dest / f"{record['filename']}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        time.sleep(1)

    if not args.dry_run:
        (dest / "attribution.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Files listed: {len(manifest)}. Dataset is a small seed, not a balanced training set.")


if __name__ == "__main__":
    main()
