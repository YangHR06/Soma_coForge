#!/usr/bin/env python3
# coding: utf-8
"""测量 AprilTag 位姿的帧间重复性 —— 直接量化"误差到底有多大"。

    python tools/measure_repeatability.py
    python tools/measure_repeatability.py --index 1 --frames 90 --size 1280,720

输出每路相机、每个标签的：
    位置 均值 / 标准差(mm) / 峰峰值(mm)
    姿态 标准差(度)
    角点像素边长、重投影 RMS

关键数字怎么读：

* 标准差(std) = 随机噪声。静止时它决定你的抖动。多帧平均能把它降 √N。
* 但它**不包含系统误差**。当前代码用 fx=width 的假内参，系统误差在 100 mm 量级，
  而随机噪声只有 0.1 mm 量级 —— 标准差很小、绝对值照错。
  所以这个脚本跑出来 std 小而 absolute 差，正好证明瓶颈是标定而不是检测。
* 重投影 RMS 大（>1 px）说明内参/畸变不对；RMS 小（<0.5 px）说明角点检得干净。
"""
import argparse
import math
import os

import cv2
import numpy as np
from pupil_apriltags import Detector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tools", "probe_frames")


def matrix_from(params):
    fx, fy, cx, cy = params
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)


def tag_object_orderings(tag_size):
    """正方形标签的 8 种顶点顺序（4 个旋转 × 2 个镜像）。

    pupil_apriltags 的 corners 顺序和"图像 Y 向下"的直觉差一次镜像，
    直接套用会得到一个约等于边长的假重投影误差。这里把 8 种顺序都算一遍，
    取误差最小的那个并锁定 —— 锁错的可能性可以忽略（差一个数量级）。
    """
    h = tag_size / 2.0
    base = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], np.float64)
    orderings = []
    for flip in (1.0, -1.0):
        mirrored = base.copy()
        mirrored[:, 1] *= flip
        for shift in range(4):
            orderings.append(np.roll(mirrored, shift, axis=0))
    return orderings


def reprojection_rms(object_points, rvec, tvec, camera_matrix, corners):
    projected, _ = cv2.projectPoints(object_points, rvec, tvec.reshape(3, 1), camera_matrix, None)
    error = projected.reshape(4, 2) - corners
    return float(np.sqrt(np.mean(np.sum(error * error, axis=1))))


def open_camera(index, size, fourcc, fps):
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame
        # 目标分辨率开不出来就退回 640x480，别直接放弃
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame
        cap.release()
    return None, None


def rotation_deg(rotation):
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))))


def measure(cap, frames, detector, params, tag_size, distortion=None, warmup=5):
    """采 frames 帧，返回 {tag_id: {...}} 的统计。

    distortion 不为空时会先对灰度图做去畸变（pupil_apriltags 不接受畸变参数，
    所以必须先 undistort 再用去畸变后的内参）。
    """
    orderings = tag_object_orderings(tag_size)
    camera_matrix = matrix_from(params)
    locked = {}
    previous = {}
    samples = {}
    mismatch = 0
    shapes = set()

    for index in range(frames + warmup):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        shapes.add(frame.shape[:2])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if distortion is not None:
            gray = cv2.undistort(gray, camera_matrix, distortion)
        tags = detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=params,
            tag_size=tag_size,
        )
        if index < warmup:
            continue
        for tag in tags:
            if int(tag.hamming) != 0 or tag.pose_t is None or tag.pose_R is None:
                mismatch += 1
                continue
            corners = np.asarray(tag.corners, np.float64).reshape(4, 2)
            rotation = np.asarray(tag.pose_R, np.float64).reshape(3, 3)
            translation = np.asarray(tag.pose_t, np.float64).reshape(3)
            rvec, _ = cv2.Rodrigues(rotation)
            tag_id = int(tag.tag_id)
            if tag_id not in locked:
                errors = [reprojection_rms(item, rvec, translation, camera_matrix, corners)
                          for item in orderings]
                locked[tag_id] = int(np.argmin(errors))
            rms = reprojection_rms(orderings[locked[tag_id]], rvec, translation, camera_matrix, corners)
            jump = 0.0
            if tag_id in previous:
                jump = rotation_deg(previous[tag_id].T @ rotation)
            previous[tag_id] = rotation
            side = float(np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]))
            samples.setdefault(tag_id, []).append({
                "t": translation,
                "R": rotation,
                "rms": rms,
                "side": side,
                "jump": jump,
                "margin": float(tag.decision_margin),
            })

    if not samples:
        return {}, shapes, mismatch

    reference = {tag_id: items[0]["R"] for tag_id, items in samples.items()}
    summary = {}
    for tag_id, items in samples.items():
        t = np.stack([item["t"] for item in items])
        angles = np.array([rotation_deg(reference[tag_id].T @ item["R"]) for item in items])
        summary[tag_id] = {
            "n": len(items),
            "t_mean": t.mean(axis=0),
            "t_std_mm": t.std(axis=0) * 1000.0,
            "t_ptp_mm": (t.max(axis=0) - t.min(axis=0)) * 1000.0,
            "angle_std_deg": float(angles.std()),
            "jump_max_deg": float(np.max([item["jump"] for item in items])),
            "rms": float(np.mean([item["rms"] for item in items])),
            "side": float(np.mean([item["side"] for item in items])),
            "margin": float(np.mean([item["margin"] for item in items])),
        }
    return summary, shapes, mismatch


def main():
    parser = argparse.ArgumentParser(description="测量 AprilTag 位姿帧间重复性")
    parser.add_argument("--cameras", default="0,1,2,3")
    parser.add_argument("--size", default="1280,720")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--tag-size", type=float, default=0.025)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--fake-intrinsics", action="store_true", default=True,
                        help="用当前代码的假内参 fx=width fy=height（默认开，用来暴露系统误差）")
    parser.add_argument("--square-intrinsics", dest="fake_intrinsics", action="store_false",
                        help="改用 fx=fy=width 的方形假设做对比")
    parser.add_argument("--intrinsics", default="", help="tools/camera_intrinsics.json，用真标定值并去畸变")
    parser.add_argument("--camera", type=int, default=None,
                        help="只测某一台相机（配合 --intrinsics 用）")
    args = parser.parse_args()

    os.makedirs(OUT, exist_ok=True)
    detector = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0,
                        quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25)
    size = tuple(int(v) for v in args.size.split(","))

    calibrations = {}
    if args.intrinsics:
        with open(args.intrinsics, encoding="utf-8") as handle:
            calibrations = json.load(handle).get("cameras", {})
        print("已载入标定值 %s（含 %s）"
              % (args.intrinsics, ", ".join(sorted(calibrations)) or "无"), flush=True)

    indices = [args.camera] if args.camera is not None else [
        int(v) for v in args.cameras.split(",") if v.strip()
    ]
    for index in indices:
        cap, frame = open_camera(index, size, args.fourcc, args.fps)
        if cap is None:
            print("相机 %d: 打不开" % index, flush=True)
            continue
        height, width = frame.shape[:2]
        path = os.path.join(OUT, "cam%d_%dx%d.png" % (index, width, height))
        cv2.imwrite(path, frame)
        print("相机 %d: %dx%d 帧率 %.1f  已存 %s"
              % (index, width, height, cap.get(cv2.CAP_PROP_FPS), os.path.basename(path)), flush=True)

        calibration = calibrations.get(str(index))
        if calibration and calibration["resolution"] == [width, height]:
            matrix = np.asarray(calibration["camera_matrix"], np.float64)
            distortion = np.asarray(calibration["distortion"], np.float64)
            fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
            params = (fx, fy, float(matrix[0, 2]), float(matrix[1, 2]))
            print("  内参 fx=%.1f fy=%.1f cx=%.1f cy=%.1f（真标定 + 去畸变）"
                  % (fx, fy, params[2], params[3]), flush=True)
        else:
            if calibration:
                print("  标定值分辨率 %s 与当前 %dx%d 不符，忽略"
                      % (calibration["resolution"], width, height), flush=True)
            distortion = None
            fx = float(width)
            fy = float(height) if args.fake_intrinsics else float(width)
            params = (fx, fy, width / 2.0, height / 2.0)
            print("  内参 fx=%.1f fy=%.1f cx=%.1f cy=%.1f（%s）"
                  % (fx, fy, width / 2.0, height / 2.0,
                     "假内参 fx=w, fy=h" if args.fake_intrinsics else "fx=fy=w"), flush=True)

        summary, shapes, mismatch = measure(cap, args.frames, detector, params, args.tag_size,
                                            distortion=distortion)
        cap.release()

        if not summary:
            print("  没有检测到 tag36h11（hamming=0 的帧 %d 个）" % mismatch, flush=True)
            continue

        print("  id   边长px  样本  z(m)     σx/σy/σz(mm)       峰峰max(mm)  角度σ(°) 跳变max(°) RMS(px)  margin", flush=True)
        for tag_id in sorted(summary):
            s = summary[tag_id]
            print("  %-4d %6.1f  %4d  %6.4f  %5.2f/%5.2f/%5.2f  %7.2f      %6.3f   %6.2f   %5.3f   %5.0f"
                  % (tag_id, s["side"], s["n"], s["t_mean"][2],
                     s["t_std_mm"][0], s["t_std_mm"][1], s["t_std_mm"][2],
                     float(s["t_ptp_mm"].max()), s["angle_std_deg"], s["jump_max_deg"],
                     s["rms"], s["margin"]), flush=True)

        sides = [s["side"] for s in summary.values()]
        rmss = [s["rms"] for s in summary.values()]
        stds = [float(np.linalg.norm(s["t_std_mm"])) for s in summary.values()]
        angles = [s["angle_std_deg"] for s in summary.values()]
        print("  汇总: 边长中位数 %.1f px | RMS 中位数 %.3f px | 位置σ中位数 %.2f mm | 角度σ中位数 %.3f°"
              % (float(np.median(sides)), float(np.median(rmss)),
                 float(np.median(stds)), float(np.median(angles))), flush=True)
        print("  提示: 随机噪声(σ)小但绝对位置错 → 标定问题；σ 大 → 检测/曝光问题", flush=True)


if __name__ == "__main__":
    main()
