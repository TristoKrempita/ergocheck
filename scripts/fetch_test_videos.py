"""Search YouTube for squat form-check videos and download the best candidates.

Uses the YouTube Data API v3 to find high-quality, side-view squat videos,
then downloads them with yt-dlp.

Usage:
    set YOUTUBE_API_KEY=your_key_here
    uv run python scripts/fetch_test_videos.py
    uv run python scripts/fetch_test_videos.py --lift squat --max-results 5
    uv run python scripts/fetch_test_videos.py --query "overhead press side view form"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

API_BASE = "https://www.googleapis.com/youtube/v3"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Pre-built search configs per lift -- tuned for good form-check footage
LIFT_SEARCHES: dict[str, dict] = {
    "squat": {
        "query": "barbell back squat side view form check set",
        "min_duration_s": 10,
        "max_duration_s": 120,
    },
    "ohp": {
        "query": "overhead press side view form check set",
        "min_duration_s": 10,
        "max_duration_s": 90,
    },
    "pullup": {
        "query": "pull up side view form check set",
        "min_duration_s": 10,
        "max_duration_s": 90,
    },
}


@dataclass
class VideoResult:
    video_id: str
    title: str
    channel: str
    duration_s: int
    view_count: int
    definition: str  # "hd" or "sd"
    url: str

    def __str__(self) -> str:
        mins = self.duration_s // 60
        secs = self.duration_s % 60
        views = f"{self.view_count:,}" if self.view_count else "?"
        # Strip non-ASCII chars (emojis etc) to avoid Windows cp1252 crashes
        safe_title = self.title.encode("ascii", errors="replace").decode("ascii")
        return (
            f"  [{self.definition.upper():>2s}] {mins}:{secs:02d}  "
            f"{views:>10s} views  {safe_title[:60]}"
        )


def _api_get(endpoint: str, params: dict, api_key: str) -> dict:
    """Make a GET request to the YouTube Data API."""
    params["key"] = api_key
    url = f"{API_BASE}/{endpoint}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def _parse_duration(iso: str) -> int:
    """Parse ISO 8601 duration (PT1M30S) to seconds."""
    iso = iso.replace("PT", "")
    total = 0
    if "H" in iso:
        h, iso = iso.split("H")
        total += int(h) * 3600
    if "M" in iso:
        m, iso = iso.split("M")
        total += int(m) * 60
    if "S" in iso:
        s = iso.replace("S", "")
        total += int(s)
    return total


def search_videos(
    query: str,
    api_key: str,
    max_results: int = 20,
    min_duration_s: int = 10,
    max_duration_s: int = 120,
) -> list[VideoResult]:
    """Search YouTube and return filtered, ranked results.

    Filters:
    - HD only (definition=high)
    - Duration in range (the API only has short/medium/long buckets, so we
      filter precisely after fetching details)
    - Sorted by view count (proxy for quality/watchability)
    """
    # Step 1: Search (returns video IDs)
    # videoDuration: "short" = <4min, "medium" = 4-20min
    search_data = _api_get("search", {
        "part": "snippet",
        "q": query,
        "type": "video",
        "videoDuration": "short",  # <4 min -- we want single sets, not tutorials
        "videoDefinition": "high",
        "maxResults": max_results,
        "order": "viewCount",
    }, api_key)

    video_ids = [item["id"]["videoId"] for item in search_data.get("items", [])]
    if not video_ids:
        print("No results found.")
        return []

    # Step 2: Get detailed metadata (duration, view count, definition)
    details = _api_get("videos", {
        "part": "contentDetails,statistics,snippet",
        "id": ",".join(video_ids),
    }, api_key)

    results: list[VideoResult] = []
    for item in details.get("items", []):
        vid = item["id"]
        snippet = item["snippet"]
        content = item["contentDetails"]
        stats = item.get("statistics", {})

        duration_s = _parse_duration(content["duration"])
        definition = content.get("definition", "sd")
        view_count = int(stats.get("viewCount", 0))

        # Filter by exact duration range
        if duration_s < min_duration_s or duration_s > max_duration_s:
            continue

        results.append(VideoResult(
            video_id=vid,
            title=snippet["title"],
            channel=snippet["channelTitle"],
            duration_s=duration_s,
            view_count=view_count,
            definition=definition,
            url=f"https://www.youtube.com/watch?v={vid}",
        ))

    # Sort by views descending (most popular = usually better production quality)
    results.sort(key=lambda r: r.view_count, reverse=True)
    return results


def download_video(url: str, output_name: str) -> Path:
    """Download a video with yt-dlp. Prefers 720p MP4."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{output_name}.mp4"

    if output_path.exists():
        print(f"  Already exists: {output_path}")
        return output_path

    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "-o", str(output_path),
        url,
    ]
    print(f"  Downloading -> {output_path.name}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Download failed: {result.stderr[:200]}")
        return output_path

    if output_path.exists():
        size_mb = output_path.stat().st_size / 1e6
        print(f"  OK ({size_mb:.1f} MB)")
    return output_path


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description="Fetch test videos from YouTube")
    parser.add_argument("--lift", default="squat", choices=list(LIFT_SEARCHES.keys()),
                        help="Lift type to search for")
    parser.add_argument("--query", default=None, help="Custom search query (overrides --lift)")
    parser.add_argument("--max-results", type=int, default=10,
                        help="Max search results to fetch")
    parser.add_argument("--download", type=int, default=3,
                        help="How many top results to download (0 = search only)")
    parser.add_argument("--api-key", default=None,
                        help="YouTube API key (or set YOUTUBE_API_KEY env var)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        print("Error: provide --api-key or set YOUTUBE_API_KEY env var")
        print()
        print("To get a key:")
        print("  1. Go to console.cloud.google.com")
        print("  2. Create a project (or pick existing)")
        print("  3. APIs & Services > Library > enable 'YouTube Data API v3'")
        print("  4. APIs & Services > Credentials > Create Credentials > API Key")
        sys.exit(1)

    lift_config = LIFT_SEARCHES.get(args.lift, LIFT_SEARCHES["squat"])
    query = args.query or lift_config["query"]
    min_dur = lift_config.get("min_duration_s", 10)
    max_dur = lift_config.get("max_duration_s", 120)

    print(f"Searching: '{query}'")
    print(f"Filters: HD, {min_dur}-{max_dur}s, sorted by views")
    print()

    results = search_videos(
        query, api_key,
        max_results=args.max_results,
        min_duration_s=min_dur,
        max_duration_s=max_dur,
    )

    if not results:
        print("No matching videos found. Try a different query.")
        sys.exit(1)

    print(f"Found {len(results)} matching videos:\n")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r}")
        print(f"     {r.url}")
        print()

    if args.download > 0:
        to_download = results[:args.download]
        print(f"\nDownloading top {len(to_download)}...\n")
        for i, r in enumerate(to_download, 1):
            safe_title = "".join(c if c.isalnum() or c in "-_ " else "" for c in r.title)
            safe_title = safe_title.strip()[:50]
            name = f"{args.lift}_{r.video_id}_{safe_title}"
            download_video(r.url, name)


if __name__ == "__main__":
    main()
