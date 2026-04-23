"""
从 captures/raw 随机抽取若干张背景，调用 compose_game_cards_on_raw.py 生成合成图+YOLO 标签。

示例（默认 10 张，输出到 datasets/qp56/gen_v2_500）：
  .\\.venv\\Scripts\\python.exe scripts\\batch_gen_v2_composites.py --count 10
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="随机批量生成 compose 合成图")
    p.add_argument("--count", type=int, default=10, help="生成张数")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=root / "datasets" / "qp56" / "gen_v2_500",
        help="输出目录",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=root / "captures" / "raw",
        help="背景 PNG 目录",
    )
    p.add_argument("--seed", type=int, default=None, help="抽样随机种子（可选）")
    args = p.parse_args()

    raw_dir = args.raw_dir.resolve()
    pngs = sorted(raw_dir.glob("*.png"))
    if not pngs:
        raise SystemExit(f"{raw_dir} 下没有 png")

    rng = random.Random(args.seed)
    k = min(args.count, len(pngs))
    sample = rng.sample(pngs, k=k)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    compose = root / "scripts" / "compose_game_cards_on_raw.py"

    for bg in sample:
        seed = rng.randint(0, 2**31 - 1)
        stem = bg.stem
        out_png = out_dir / f"{stem}_gen2.png"
        out_txt = out_dir / f"{stem}_gen2.txt"
        cmd = [
            sys.executable,
            str(compose),
            "--bg",
            str(bg),
            "--out",
            str(out_png),
            "--yolo-labels",
            str(out_txt),
            "--seed",
            str(seed),
        ]
        subprocess.run(cmd, check=True, cwd=str(root))

    print(f"已生成 {k} 组 -> {out_dir}")


if __name__ == "__main__":
    main()
