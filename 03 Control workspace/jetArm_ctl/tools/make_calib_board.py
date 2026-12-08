#!/usr/bin/env python3
# coding: utf-8
"""生成一张 A4 的 Charuco 标定板，按 1:1 物理尺寸打印。

    python tools/make_calib_board.py
    python tools/make_calib_board.py --square-mm 30 --cols 6 --rows 9

输出（都在 tools/calib_board/ 下）：
    charuco_A4_300dpi.png   打印用，300 DPI，含 DPI 元数据
    charuco_board.json      标定板几何参数，给 calibrate_intrinsics.py 读
    charuco_preview.png     屏幕上看的缩略图

打印要求（很重要，否则标定结果会差一个比例）：

1. 用「实际大小 / 100% / Actual size」，**不要**选「适应页面」「缩放以适合」。
2. 打印完用卡尺或直尺量一下图下方的 100 mm 标尺，必须正好 100 mm。
   差 1% 就意味着内参差 1%。
3. 贴在硬板（亚克力/铝板）上，保证平面度。纸皱了标定就废了。
4. 不要用相纸/光面纸 —— 反光会让角点定位变差。普通哑光纸最好。

为什么用 Charuco 而不是棋盘格：Charuco 只需要看到一部分角点就能算，
不容易凑不够棋盘格的数量；而且 ArUco 编码让角点归属唯一，不会错行错列。
"""
import argparse
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tools", "calib_board")

A4_MM = (210.0, 297.0)


def build(cols, rows, square_mm, marker_mm, dpi, dictionary_name):
    dictionary_id = getattr(cv2.aruco, dictionary_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm, marker_mm, dictionary)

    px_per_mm = dpi / 25.4
    board_px = (int(round(cols * square_mm * px_per_mm)),
                int(round(rows * square_mm * px_per_mm)))
    board_image = board.generateImage(board_px, 0, 1)

    canvas_px = (int(round(A4_MM[0] * px_per_mm)), int(round(A4_MM[1] * px_per_mm)))
    canvas = np.full((canvas_px[1], canvas_px[0]), 255, np.uint8)
    offset_x = (canvas_px[0] - board_px[0]) // 2
    offset_y = (canvas_px[1] - board_px[1]) // 2 - int(round(15 * px_per_mm))
    canvas[offset_y:offset_y + board_px[1], offset_x:offset_x + board_px[0]] = board_image

    # 100 mm 标尺：打印后拿尺子量，用来确认打印机没有缩放
    bar_y = canvas_px[1] - int(round(12 * px_per_mm))
    bar_x0 = int(round(20 * px_per_mm))
    bar_x1 = bar_x0 + int(round(100 * px_per_mm))
    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), 0, 3)
    for tick in (bar_x0, bar_x1):
        cv2.line(canvas, (tick, bar_y - 12), (tick, bar_y + 12), 0, 3)
    cv2.putText(canvas, "100 mm - verify with a ruler", (bar_x0, bar_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)

    metadata = {
        "cols": int(cols),
        "rows": int(rows),
        "square_mm": float(square_mm),
        "marker_mm": float(marker_mm),
        "dictionary": dictionary_name,
        "dpi": int(dpi),
        "corners": int((cols - 1) * (rows - 1)),
        "note": "square_mm 是任意单位也没关系（内参标定不需要真实尺寸），但必须和打印出来的实际尺寸一致",
    }
    return board, canvas, metadata


def main():
    parser = argparse.ArgumentParser(description="生成 A4 Charuco 标定板")
    parser.add_argument("--cols", type=int, default=7, help="横向方格数")
    parser.add_argument("--rows", type=int, default=10, help="纵向方格数")
    parser.add_argument("--square-mm", type=float, default=25.0, help="方格边长，毫米")
    parser.add_argument("--marker-mm", type=float, default=18.0, help="ArUco 编码边长，毫米")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--dictionary", default="DICT_5X5_1000")
    parser.add_argument("--no-pil", action="store_true", help="没有 Pillow 时用 cv2 写文件（不带 DPI 元数据）")
    args = parser.parse_args()

    if args.marker_mm >= args.square_mm:
        parser.error("marker-mm 必须小于 square-mm")
    if (args.cols * args.rows) // 2 > 1000 and args.dictionary == "DICT_5X5_1000":
        parser.error("这个尺寸需要的 marker 数超过字典容量，换 DICT_6X6_1000 或减少行列")

    board, canvas, metadata = build(args.cols, args.rows, args.square_mm,
                                    args.marker_mm, args.dpi, args.dictionary)
    os.makedirs(OUT, exist_ok=True)

    png_path = os.path.join(OUT, "charuco_A4_300dpi.png")
    saved_with_dpi = False
    if not args.no_pil:
        try:
            from PIL import Image
            Image.fromarray(canvas).save(png_path, dpi=(args.dpi, args.dpi))
            saved_with_dpi = True
        except ImportError:
            pass
    if not saved_with_dpi:
        cv2.imwrite(png_path, canvas)
        print("警告：没有 Pillow，PNG 不含 DPI 信息，打印时务必手动确认比例", flush=True)

    # 自检：生成的板能不能被自己的检测器认出来
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(canvas)
    detected = 0 if ids is None else int(len(ids))

    preview = cv2.resize(canvas, (canvas.shape[1] // 4, canvas.shape[0] // 4),
                         interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "charuco_preview.png"), preview)

    meta_path = os.path.join(OUT, "charuco_board.json")
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print("标定板已生成：%s" % png_path, flush=True)
    print("  版面 %.0f x %.0f mm，%d x %d 方格，方格 %.1f mm，编码 %.1f mm，共 %d 个内角点"
          % (A4_MM[0], A4_MM[1], args.cols, args.rows,
             args.square_mm, args.marker_mm, metadata["corners"]), flush=True)
    print("  自检：检测到 %d 个角点%s"
          % (detected, "" if detected else "（生成异常，请检查参数）"), flush=True)
    print("  几何参数：%s" % meta_path, flush=True)
    print("  缩略图：%s" % os.path.join(OUT, "charuco_preview.png"), flush=True)
    print("下一步：打印 -> 量 100 mm 标尺 -> python tools/calibrate_intrinsics.py --camera 1", flush=True)


if __name__ == "__main__":
    main()
