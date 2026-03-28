from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from newslens.ui import build_ui


def main() -> None:
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
