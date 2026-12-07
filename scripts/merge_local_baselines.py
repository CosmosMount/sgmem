"""Compatibility entry point for the SGMem shard merge command."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sgmem.eval.shards import main

if __name__ == "__main__":
    main()
