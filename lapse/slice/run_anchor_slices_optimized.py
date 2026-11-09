#!/usr/bin/env python3
"""Juliet entrypoint for the shared bounded Joern slicer.

Existing CLI flags remain accepted. Extra lexical root expansion is off for
Juliet unless --expand-anchors is explicitly supplied.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cvefixes.slice.run_slices import main

if __name__ == "__main__":
    main(default_script=Path(__file__).with_name("slice_by_anchor_line_env_optimized.scala"),
         expand_anchors_default=False)
