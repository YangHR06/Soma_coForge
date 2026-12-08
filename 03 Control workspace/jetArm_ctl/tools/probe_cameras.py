#!/usr/bin/env python3
# coding: utf-8
"""相机能力探测 + 当前识别误差体检。

在能访问相机的桌面上运行（服务/沙箱会话里跑不起来）:

    python tools/probe_cameras.py
    python tools/probe_cameras.py --cameras 1,2 --size 1280,720 --fourcc MJPG
    python tools/probe_cameras.py --save            # 另外把一帧存到 tools/probe_frames/

它回答四个问题：

1. 每路相机实际协商到的 分辨率 / 帧率 / 像素格式 是什么？
2. 能不能开到 1280x720（标签像素宽度翻倍，精度线性提升）？
3. 标签在画面里到底有多少像素宽？（决定位姿精度上限的关键数字）
4. 用当前假内参（fx=width, fy=height）时的 PnP 重投影残差有多大？
   —— 残差小说明角点噪声是主因；残差大且随画面位置变化说明内参错了。

第 4 项是加一行代码就能做的诊断：这是区分「标定问题」和「检测噪声问题」的最快手段。
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

try:
    from pupil_apriltags import Detector
except ImportError:
    print("缺少 pupil_apriltags：pip install pupil_apriltags", flush=True)
    raise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKENDS = (("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW))


def fourcc_text(value):
    value = int(value)
    if value <= 0:
        return "----"
    return "".join(chr((value >> (8 * i)) & 0xFF) for i in range(4))


def open_camera(index, width, height, fourcc, fps):
    """按 MSMF -> DSHOW 的顺序尝试，返回 (cap, 后端名)。"""
    for name, backend in BACKENDS:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, name
        cap.release()
    return None, None


def measure_tag(tag, camera_params, tag_size):
    """返回 (边长像素, PnP 重投影 RMS 像素)。"""
    corners = np.asarray(tag.corners, np.float64).reshape(4, 2)
    side = float(np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]))
    if tag.pose_t is None or tag.pose_R is None:
        return side, float("nan")

    half = tag_size / 2.0
    object_points = np.array([
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ], np.float64)
    rvec, _ = cv2.Rodrigues(np.asarray(tag.pose_R, np.float64).reshape(3, 3))
    tvec = np.asarray(tag.pose_t, np.float64).reshape(3, 1)
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, np.asarray(camera_params, np.float64), None)
    error = projected.reshape(4, 2) - corners
    return side, float(np.sqrt(np.mean(np.sum(error * error, axis=1))))


def describe(cap, frame, backend):
    return {
        "backend": backend,
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "fourcc": fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)),
    }


def probe(index, args, detector):
    cap, backend = open_camera(index, args.size[0], args.size[1], args.fourcc, args.fps)
    if cap is None:
        print("相机 %d：打不开（尝试过 MSMF / DSHOW）" % index, flush=True)
        return None

    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("相机 %d：打开成功但取不到帧" % index, flush=True)
            return None

        info = describe(cap, frame, backend)
        print("相机 %d：后端 %s  %dx%d  %.1f fps  %s"
              % (index, info["backend"], info["width"], info["height"], info["fps"], info["fourcc"]), flush=True)

        height, width = frame.shape[:2]
        # 故意沿用当前 apriltag_detect.py 的假内参，让残差把问题暴露出来。
        fake = (float(width), float(height), width / 2.0, float(height / 2.0))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tags = detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=fake,
            tag_size=args.tag_size,
        )
        tags = sorted((t for t in tags if int(t.hamming) == 0), key=lambda t: t.tag_id)

        if not tags:
            print("    画面里没有 tag36h11（曝光/对焦/距离先确认一下）", flush=True)
        else:
            print("    id    边长px   像素中心        PnP-t(m)                重投影RMS(px)  一像素=mm", flush=True)
            for tag in tags:
                side, rms = measure_tag(tag, fake, args.tag_size)
                cx, cy = tag.center
                t = np.asarray(tag.pose_t, np.float64).reshape(3)
                mm_per_px = 1000.0 * float(t[2]) / fake[0]
                print("    %-5d %6.1f  (%6.1f,%6.1f)  (%7.4f,%7.4f,%7.4f)  %8.3f      %6.3f"
                      % (int(tag.tag_id), side, cx, cy, t[0], t[1], t[2], rms, mm_per_px), flush=True)

            if tags:
                sides = [measure_tag(t, fake, args.tag_size)[0] for t in tags]
                rmss = [measure_tag(t, fake, args.tag_size)[1] for t in tags]
                print("    汇总：标签边长 中位数 %.1f px（最小 %.1f）｜重投影 RMS 中位数 %.3f px"
                      % (float(np.median(sides)), float(np.min(sides)), float(np.nanmedian(rmss))), flush=True)
                print("    参考：0.1° 姿态分辨要求角点精度 < 0.1 px；标签边长每翻一倍，精度线性翻倍",
                      flush=True)

        if args.save:
            folder = os.path.join(ROOT, "tools", "probe_frames")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, "cam_%d_%dx%d.png" % (index, width, height))
            cv2.imwrite(path, frame)
            print("    已保存 %s" % path, flush=True)
        return info
    finally:
        cap.release()


def list_video_devices():
    """用 PnP 列出 Windows 上真实存在的成像设备，不依赖 OpenCV 的索引猜测。"""
    import subprocess
    script = (
        "Get-PnpDevice -PresentOnly | "
        "Where-Object { $_.Class -eq 'Camera' -or $_.FriendlyName -match 'Astra|Orbbec|Camera' } | "
        "Select-Object Status,Class,FriendlyName,InstanceId | Format-Table -AutoSize -Wrap"
    )
    print("=== Windows 成像设备 ===", flush=True)
    print(subprocess.run(["powershell", "-NoProfile", "-Command", script],
                         capture_output=True, text=True).stdout, flush=True)


def main():
    parser = argparse.ArgumentParser(description="探测相机能力并体检当前识别精度")
    parser.add_argument("--cameras", default="0,1,2,3", help="要试的相机序号")
    parser.add_argument("--size", default="640,480", help="尝试的分辨率，例如 1280,720")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="", help="像素格式，例如 MJPG。留空则不设置")
    parser.add_argument("--tag-size", type=float, default=0.025, help="标签黑框外缘边长，米")
    parser.add_argument("--save", action="store_true", help="保存一帧到 tools/probe_frames/")
    args = parser.parse_args()

    args.size = tuple(int(v) for v in args.size.split(","))
    args.cameras = [int(v) for v in args.cameras.split(",") if v.strip()]

    detector = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0,
                        quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25)

    list_video_devices()
    print("=== 逐路探测（尝试 %dx%d%s）==="
          % (args.size[0], args.size[1], " " + args.fourcc if args.fourcc else ""), flush=True)
    for index in args.cameras:
        probe(index, args, detector)
    print("=== 完成 ===", flush=True)


if __name__ == "__main__":
    main()
