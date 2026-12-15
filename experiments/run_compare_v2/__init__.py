"""Input selection utilities used by the comparison tests."""

from pathlib import Path
from typing import List, Optional


def collect_html_shots(shots_dir: Path, max_shots: Optional[int] = None) -> List[Path]:
    """Collect .html shots from either a flat folder or nested `<shot>/index.html` layouts."""
    flat = sorted(shots_dir.glob("*.html"))
    if flat:
        files = flat
    else:
        files = sorted(shots_dir.glob("*/*.html"))
    if not files:
        raise FileNotFoundError(f"No .html files found in {shots_dir}")
    return files[:max_shots] if max_shots is not None else files


def shot_label_from_path(html_path: Path) -> str:
    """Use parent directory name when file is `index.html`, otherwise use stem."""
    if html_path.stem.lower() == "index":
        return html_path.parent.name
    return html_path.stem


def parse_baselines(spec: str) -> List[str]:
    valid = {"dct", "videoseal", "pixelseal"}
    items = [x.strip().lower() for x in spec.split(",") if x.strip()]
    unknown = [x for x in items if x not in valid]
    if unknown:
        raise ValueError(f"Unknown baseline(s): {unknown}. Supported: {sorted(valid)}")
    return items
