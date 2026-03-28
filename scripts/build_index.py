from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from newslens.logging_utils import configure_logging
from newslens.service import NewsLensService


def main() -> None:
    configure_logging()
    NewsLensService()
    print("NewsLens index is ready.")


if __name__ == "__main__":
    main()
