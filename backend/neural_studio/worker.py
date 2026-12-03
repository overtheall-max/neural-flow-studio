"""Isolated local compute worker; stdout is the JSONL event channel."""
import argparse
import json
from pathlib import Path
import sys
import traceback

from .engine import execute


def main(argv=None):
    parser = argparse.ArgumentParser(description="Neural Flow Studio 本机训练工作进程")
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args(argv)
    def emit(event):
        print(json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = execute(request, emit)
        return 0 if not result.get("cancelled") else 0
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

