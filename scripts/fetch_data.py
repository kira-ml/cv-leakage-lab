"""Download and cache the ETF panel used by the real track."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.realdata import RealDataConfig, fetch_raw  # noqa: E402


def main() -> None:
    cfg = RealDataConfig()
    close, volume = fetch_raw(cfg)
    print(f"close {close.shape}, volume {volume.shape}")
    print(f"manifest: {Path(cfg.raw_dir) / 'manifest.json'}")


if __name__ == "__main__":
    main()
