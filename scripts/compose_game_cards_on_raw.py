"""
在原始游戏截图上按「像素坐标、左上角 (0,0)」合成对手出牌区、手牌区、地主标记。

默认矩形（与当前需求表一致，可在代码顶部常量或参数中改）：
  - 对手出牌区：见 OPPONENT；54 张牌不重叠，优先宽约 30px 再按格放入；27 列×2 行，
    第二行与第一行之间竖直间隔 OPP_ROW_GAP（默认 5px）。
  - 我的手牌区：见 HAND 常量；素材不缩放，随机选最多 20 张，无缝紧挨、单行居中。
    「待出牌」：从当前手牌序列末尾随机取 0~pending_max 张，在**相同 x 位置**上整体上移 hand_lift 像素（默认 20），
    其余张留在主力手牌行；两行互不重叠（竖直错开）。
  - 地主·区间①：(1100,190)-(1135,255)
  - 地主·区间②：(135,0)-(168,580)
  Landlord.png 只在区间①或②之一出现一次；地主单独顶层合成，保证不被手牌/对手牌盖住。

示例：
  .\\.venv\\Scripts\\python.exe scripts\\compose_game_cards_on_raw.py ^
    --bg captures\\raw\\cap_20260421_010957_325.png ^
    --out datasets\\qp56\\synth\\cap_20260421_010957_325_synth_v2.png ^
    --yolo-labels datasets\\qp56\\synth\\cap_20260421_010957_325_synth_v2.txt ^
    --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image


# 像素矩形：x1,y1,x2,y2 为**闭区间**右下像素坐标（与常见画图工具一致），宽=x2-x1+1 ——
# 但 PIL paste 用左上角 + 宽高，这里统一按「左闭右开」换算：区域宽度 = x2_exclusive - x1
# 用户表宽 = x2-x1 若用户写 x2=180,x1=120 则宽 60 → 使用 x 范围 [120, 180) 即 x2_exclusive=180
OPPONENT = (220, 170, 1100, 380)  # x1,y1,x2_excl,y2_excl 宽 880 高 190
OPP_ROW_GAP = 5  # 对手第 2 行与第 1 行之间的竖直间距（像素）
HAND = (0, 340, 1200, 580)
LANDLORD_1 = (1100, 190, 1135, 255)  # 用户表 x2=1135 → 宽 35 → 若闭区间则 1135-1100+1=36，按用户宽 35 用 [1100,1135)
LANDLORD_2 = (135, 0, 168, 580)


def read_qp56_class_order(root: Path) -> list[str]:
    p = root / "datasets" / "qp56" / "classes.txt"
    if not p.is_file():
        raise SystemExit(f"找不到类别文件: {p}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_stems(qp_dir: Path) -> list[str]:
    stems: list[str] = []
    for f in sorted(qp_dir.glob("*.png")):
        if f.stem in {"Landlord", "timer"}:
            continue
        stems.append(f.stem)
    if len(stems) != 54:
        raise SystemExit(f"期望 54 张牌素材（排除 Landlord/timer），实际 {len(stems)} 于 {qp_dir}")
    return stems


def scale_to_width(im: Image.Image, target_w: int) -> Image.Image:
    w, h = im.size
    ratio = target_w / w
    nh = max(1, int(round(h * ratio)))
    return im.resize((target_w, nh), Image.Resampling.LANCZOS)


def scale_to_fit_cell(im: Image.Image, cell_w: float, cell_h: float) -> Image.Image:
    w, h = im.size
    s = min(cell_w / w, cell_h / h)
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def paste_rgba(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    if src.mode != "RGBA":
        src = src.convert("RGBA")
    dst.paste(src, (x, y), src)


def yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, iw: int, ih: int) -> str:
    bw = max(1e-6, x2 - x1)
    bh = max(1e-6, y2 - y1)
    cx = ((x1 + x2) / 2) / iw
    cy = ((y1 + y2) / 2) / ih
    nw = bw / iw
    nh = bh / ih
    return f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def fit_inside(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = im.size
    s = min(max_w / w, max_h / h, 1.0)
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def clip_rect(
    x1: int, y1: int, x2_excl: int, y2_excl: int, iw: int, ih: int
) -> tuple[int, int, int, int]:
    x1c = max(0, min(x1, iw - 1))
    y1c = max(0, min(y1, ih - 1))
    x2c = max(x1c + 1, min(x2_excl, iw))
    y2c = max(y1c + 1, min(y2_excl, ih))
    return x1c, y1c, x2c, y2c


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="在 raw 截图上按像素矩形合成牌面（不重叠）")
    p.add_argument("--bg", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qp-dir", type=Path, default=root / "captures" / "qp" / "images")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--hand-max", type=int, default=20, help="手牌区最多张数")
    p.add_argument(
        "--hand-lift",
        type=int,
        default=20,
        help="待出牌相对主力手牌行向上平移像素（选中上移）",
    )
    p.add_argument(
        "--pending-max",
        type=int,
        default=5,
        help="待出牌最多张数（从手牌序列末尾抽取，0 表示随机含 0）",
    )
    p.add_argument("--yolo-labels", type=Path, default=None)
    p.add_argument("--no-landlord", action="store_true")
    p.add_argument(
        "--opp-row-gap",
        type=int,
        default=OPP_ROW_GAP,
        help="对手出牌区第 2 行与第 1 行之间的竖直间距（像素）",
    )
    args = p.parse_args()

    bg_path = args.bg.resolve()
    if not bg_path.is_file():
        raise SystemExit(f"找不到背景: {bg_path}")
    qp_dir = args.qp_dir.resolve()
    rng = random.Random(args.seed)
    names = read_qp56_class_order(root)
    stem_to_id = {n: i for i, n in enumerate(names)}
    stems = load_stems(qp_dir)

    bg = Image.open(bg_path).convert("RGBA")
    iw, ih = bg.size

    ox1, oy1, ox2, oy2 = clip_rect(*OPPONENT, iw, ih)
    hx1, hy1, hx2, hy2 = clip_rect(*HAND, iw, ih)
    l1 = clip_rect(*LANDLORD_1, iw, ih)
    l2 = clip_rect(*LANDLORD_2, iw, ih)

    ow, oh = ox2 - ox1, oy2 - oy1
    hw, hh = hx2 - hx1, hy2 - hy1
    if ow < 2 or oh < 2 or hw < 2 or hh < 2:
        raise SystemExit("对手区或手牌区裁剪后过小")

    labels: list[str] = []

    def add_label(stem: str, x1: float, y1: float, x2: float, y2: float) -> None:
        if stem not in stem_to_id:
            return
        labels.append(yolo_line(stem_to_id[stem], x1, y1, x2, y2, iw, ih))

    # --- 对手：27 列 x 2 行 = 54 格；行间留 opp_row_gap（默认 5px）---
    ncols, nrows = 27, 2
    opp_row_gap = max(0, args.opp_row_gap)
    if oh <= opp_row_gap:
        raise SystemExit(f"对手区高度 {oh} 不足以容纳行间间隔 {opp_row_gap}")
    cell_w = ow / ncols
    cell_h = (oh - opp_row_gap) / nrows
    opp_order = stems[:]
    rng.shuffle(opp_order)
    for idx, st in enumerate(opp_order):
        col = idx % ncols
        row = idx // ncols
        raw = Image.open(qp_dir / f"{st}.png").convert("RGBA")
        im30 = scale_to_width(raw, 30)
        im = scale_to_fit_cell(im30, cell_w, cell_h)
        cw, ch = im.size
        cx0 = ox1 + col * cell_w + cell_w / 2
        y_row_top = oy1 + row * (cell_h + opp_row_gap)
        cy0 = y_row_top + cell_h / 2
        x = int(round(cx0 - cw / 2))
        y = int(round(cy0 - ch / 2))
        x = max(ox1, min(x, ox2 - cw))
        y = max(oy1, min(y, oy2 - ch))
        paste_rgba(bg, im, x, y)
        add_label(st, float(x), float(y), float(x + cw), float(y + ch))

    # --- 手牌：不缩放，最多 hand_max 张，单行不重叠 ---
    hand_pick = min(args.hand_max, len(stems))
    hand_stems = stems[:]
    rng.shuffle(hand_stems)
    hand_stems = hand_stems[:hand_pick]
    hand_imgs = [Image.open(qp_dir / f"{st}.png").convert("RGBA") for st in hand_stems]
    widths = [im.size[0] for im in hand_imgs]
    heights = [im.size[1] for im in hand_imgs]
    max_h = max(heights)
    gap = 0
    total_w = sum(widths) + gap * (len(widths) - 1) if widths else 0
    if max_h > hh:
        raise SystemExit(f"手牌原始高度 {max_h} 大于手牌区高度 {hh}，无法「不缩放」放入")
    if total_w > hw:
        raise SystemExit(
            f"手牌共 {hand_pick} 张原宽合计约 {total_w}px，超过手牌区宽度 {hw}px；"
            f"请加大手牌区或减少 --hand-max"
        )
    y0 = hy1 + (hh - max_h) // 2
    x_start = hx1 + (hw - total_w) // 2
    m_pending = rng.randint(0, min(args.pending_max, hand_pick))
    n_main = hand_pick - m_pending
    y_pend = max(hy1, y0 - args.hand_lift)
    if y_pend + max_h > hy2:
        raise SystemExit(
            f"待出牌上移后超出下手牌区下沿：y_pend={y_pend} 牌高={max_h} hy2={hy2}，"
            f"可增大 HAND 高度或减小 --hand-lift"
        )

    x_run = x_start
    for i in range(n_main):
        st, im = hand_stems[i], hand_imgs[i]
        w, h = im.size
        paste_rgba(bg, im, int(x_run), int(y0))
        add_label(st, float(x_run), float(y0), float(x_run + w), float(y0 + h))
        x_run += w + gap

    for i in range(n_main, hand_pick):
        st, im = hand_stems[i], hand_imgs[i]
        w, h = im.size
        paste_rgba(bg, im, int(x_run), int(y_pend))
        add_label(st, float(x_run), float(y_pend), float(x_run + w), float(y_pend + h))
        x_run += w + gap

    # --- 地主：二选一；单独顶层合成，保证压在手牌/对手牌之上 ---
    top = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    if not args.no_landlord:
        ll_path = qp_dir / "Landlord.png"
        if not ll_path.is_file():
            raise SystemExit(f"找不到地主素材: {ll_path}")
        ll_im = Image.open(ll_path).convert("RGBA")
        use_r1 = rng.random() < 0.5
        rx1, ry1, rx2, ry2 = (l1 if use_r1 else l2)
        mw, mh = rx2 - rx1, ry2 - ry1
        ll_fit = fit_inside(ll_im, max(1, mw - 2), max(1, mh - 2))
        lw, lh = ll_fit.size
        lx = int(rx1 + (mw - lw) / 2)
        ly = int(ry1 + (mh - lh) / 2)
        paste_rgba(top, ll_fit, lx, ly)
        add_label("Landlord", float(lx), float(ly), float(lx + lw), float(ly + lh))
    bg = Image.alpha_composite(bg, top)

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out_path, format="PNG")

    if args.yolo_labels:
        lp = args.yolo_labels.resolve()
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
        print(f"已写标签: {lp} ({len(labels)} 行)")

    print(f"已写图片: {out_path} ({iw}x{ih}) seed={args.seed}")


if __name__ == "__main__":
    main()
