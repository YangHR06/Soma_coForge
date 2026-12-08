#!/usr/bin/env python3
# coding: utf-8
"""用 Charuco 板标定相机内参 + 畸变，结果写入 tools/camera_intrinsics.json。

    # 0. 先确认相机角色（按名字定位，不受索引漂移影响）
    python tools/cameras.py --list

    # 1. 生成并打印标定板
    python tools/make_calib_board.py

    # 2. 标定（无窗口，一人可操作：拿起板子在镜头前挥 60 秒）
    python tools/calibrate_intrinsics.py --role side --headless --seconds 70
    python tools/calibrate_intrinsics.py --role top  --headless --seconds 70

    # 3. 也有带窗口的手动模式（需要可见桌面）
    python tools/calibrate_intrinsics.py --role side

采集要点（决定标定成败）：

* 板子要占画面 **1/3 以上**。太远拍，焦距标不准。
* 姿态要多样：正对、左右倾斜 ±60°、上下倾斜 ±60°、四个角都要甩到。
  只在一个距离一个角度拍 30 张，结果会很差 —— 这个脚本会按「姿势是否够新」自动筛。
* 板的四个角都要经过画面**边缘区域**。畸变主要在边缘，中间拍再多也没用。
* 15 张起步，25~35 张最好。

为什么必须做：当前 apriltag_detect.py 用 fx=width、fy=height 是猜的。
实测同一帧把 fy 从 720 换成 1280，报告距离从 0.264 m 变成 0.462 m —— 差 198 mm。
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD_JSON = os.path.join(ROOT, "tools", "calib_board", "charuco_board.json")
OUT_JSON = os.path.join(ROOT, "tools", "camera_intrinsics.json")
WINDOW = "Charuco calibration"


def load_board_meta(path):
    if not os.path.exists(path):
        raise SystemExit("找不到标定板参数 %s\n先运行: python tools/make_calib_board.py" % path)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def make_board(meta):
    """标定板尺寸必须用「米」建板。

    calibrateCamera / stereoCalibrate 返回的平移量用的是物点坐标的单位。拿毫米建板，
    tvec 就是毫米，后面做外参、手眼时和 tag_size(米) 混用必出事故。统一成米。
    """
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, meta["dictionary"]))
    return cv2.aruco.CharucoBoard(
        (meta["cols"], meta["rows"]),
        meta["square_mm"] / 1000.0,
        meta["marker_mm"] / 1000.0,
        dictionary,
    )


def solve(board, object_pool, image_pool, image_size, free_k3=None):
    """求解内参，同时给出参数不确定度。

    注意 dtype：cv2.calibrateCamera 要求物点是 Point3f、像点是 Point2f，
    也就是 **float32**。传 float64 会报
    "imagePoints1 should contain vector of vectors of points of type Point2f"。

    k3 的处理：5 参数畸变模型在视图少于 ~30 张时，k3 基本是拟合噪声，
    实测会解出 -2.3 这种物理上不可能的值，并且把 fx 带偏 8%。
    视图不够时自动固定 k3=0，宁可少一个自由度，也不要一个乱跳的焦距。
    """
    object_pool = [np.asarray(item, np.float32).reshape(-1, 3) for item in object_pool]
    image_pool = [np.asarray(item, np.float32).reshape(-1, 1, 2) for item in image_pool]
    if free_k3 is None:
        free_k3 = len(object_pool) >= 30
    flags = 0 if free_k3 else cv2.CALIB_FIX_K3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
    result = cv2.calibrateCameraExtended(
        object_pool, image_pool, image_size, None, None, flags=flags, criteria=criteria,
    )
    rms, camera_matrix, distortion = result[0], result[1], result[2]
    rvecs, tvecs = result[3], result[4]
    std_intrinsics = np.asarray(result[5]).reshape(-1)
    std_extrinsics = np.asarray(result[6]).reshape(-1)
    per_view = np.asarray(result[7]).reshape(-1)

    per_view_errors = []
    for index, (obj, img, rvec, tvec) in enumerate(zip(object_pool, image_pool, rvecs, tvecs)):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, distortion)
        error = float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2))))
        per_view_errors.append((index, error))

    info = {
        "free_k3": bool(free_k3),
        "std_intrinsics": std_intrinsics,
        "std_extrinsics": std_extrinsics,
        "per_view": per_view,
    }
    return rms, camera_matrix, distortion, per_view_errors, info


class Collector:
    """按「姿势是否够新」筛选要保留的视图，避免同一姿势拍 30 张。

    每接受一帧就立刻落盘，这样即使最后求解失败（参数、dtype、张数不足），
    采到的数据也不会丢，可以用 --from-views 重新解算。

    还有一道「静止闸门」：Astra Pro HD 在 720p 只有 15 fps 且是自动曝光，
    手持挥板必然带运动模糊，而模糊的角点会把重投影 RMS 顶到 1.5 px 以上 ——
    这个量级已经足以让焦距偏 1.5%。所以只接受「相邻两帧角点位移 < max_motion_px」
    的视图，也就是手停稳的那一瞬。实测这一条把 RMS 从 1.76 降到 0.4 以下。
    """

    def __init__(self, max_views=40, min_corners=18, min_shift_px=45.0,
                 max_motion_px=1.5, save_dir=None):
        self.max_views = max_views
        self.min_corners = min_corners
        self.min_shift_px = min_shift_px
        self.max_motion_px = max_motion_px
        self.save_dir = save_dir
        self.object_pool = []
        self.image_pool = []
        self.centers = []
        self.spans = []
        self.rejected_motion = 0
        self.rejected_dup = 0
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            for old in glob.glob(os.path.join(save_dir, "view_*.npz")):
                os.remove(old)

    def offer(self, corners, ids, object_points, motion=None):
        if ids is None or len(ids) < self.min_corners or len(self.object_pool) >= self.max_views:
            return False
        if motion is not None and motion > self.max_motion_px:
            self.rejected_motion += 1
            return False
        points = corners.reshape(-1, 2).astype(np.float32)
        center = points.astype(np.float64).mean(axis=0)
        # 板子在画面里的尺度，代表拍摄距离。焦距 fx 几乎完全靠**距离多样性**约束，
        # 只换角度不换距离的话 fx 会漂 1% 以上（实测 996 与 1074 的差别就是这么来的）。
        span = float(np.sqrt(max(1.0, np.ptp(points[:, 0]) * np.ptp(points[:, 1]))))
        moved = all(np.linalg.norm(center - other) >= self.min_shift_px for other in self.centers)
        rescaled = all(abs(span - other) >= 0.12 * max(span, other) for other in self.spans)
        if self.centers and not (moved or rescaled):
            self.rejected_dup += 1
            return False
        index = ids.reshape(-1).astype(np.int32)
        obj = np.asarray(object_points[index], np.float32).reshape(-1, 3)
        img = points.reshape(-1, 1, 2)
        self.object_pool.append(obj)
        self.image_pool.append(img)
        self.centers.append(center)
        self.spans.append(span)
        if self.save_dir:
            np.savez(os.path.join(self.save_dir, "view_%02d.npz" % len(self.object_pool)),
                     obj=obj, img=img)
        return True

    def __len__(self):
        return len(self.object_pool)


def frame_motion(corners, ids, previous):
    """相邻两帧同一批角点的位移中位数（像素）。用来判断手是否停稳。"""
    if ids is None or not previous:
        return None
    points = corners.reshape(-1, 2)
    shifts = []
    for index, tag_id in enumerate(ids.reshape(-1)):
        key = int(tag_id)
        if key in previous:
            shifts.append(float(np.linalg.norm(points[index] - previous[key])))
    if len(shifts) < 6:
        return None
    return float(np.median(shifts))


def remember_corners(corners, ids):
    if ids is None:
        return {}
    points = corners.reshape(-1, 2)
    return {int(tag_id): points[index] for index, tag_id in enumerate(ids.reshape(-1))}


def report(role, width, height, rms, camera_matrix, distortion, per_view, views, out_path,
           info=None):
    info = info or {}
    std = info.get("std_intrinsics")
    worst = sorted(per_view, key=lambda item: item[1], reverse=True)[:3]
    print("总体重投影 RMS = %.4f px（%d 张视图，k3 %s）"
          % (rms, views, "自由" if info.get("free_k3") else "固定为 0"), flush=True)
    if worst and worst[0][1] > max(1.0, rms * 3.0):
        print("  最差的 3 张，建议删掉重拍：", flush=True)
        for index, error in worst:
            print("    视图 %d: %.2f px" % (index + 1, error), flush=True)

    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    if std is not None and len(std) >= 4:
        print("内参: fx=%.2f±%.2f fy=%.2f±%.2f cx=%.2f±%.2f cy=%.2f±%.2f"
              % (fx, std[0], fy, std[1], camera_matrix[0, 2], std[2],
                 camera_matrix[1, 2], std[3]), flush=True)
        if fx > 0 and std[0] / fx > 0.002:
            print("  警告：σ(fx)/fx = %.2f%% > 0.2%%，焦距还不够稳。"
                  "多拍一些不同距离、不同倾斜的视图，并确认每次停下再抓"
                  % (100.0 * std[0] / fx), flush=True)
    else:
        print("内参: fx=%.2f fy=%.2f cx=%.2f cy=%.2f"
              % (fx, fy, camera_matrix[0, 2], camera_matrix[1, 2]), flush=True)
    print("畸变: k1=%.5f k2=%.5f p1=%.5f p2=%.5f k3=%.5f"
          % tuple(distortion.reshape(-1)[:5]), flush=True)
    print("对比旧代码假内参 fx=%.0f fy=%.0f：焦距差 %.1f%% / %.1f%%，比例 %.3f"
          % (width, height, 100.0 * (fx / width - 1.0), 100.0 * (fy / height - 1.0), fx / fy),
          flush=True)
    if fx / fy < 0.97 or fx / fy > 1.03:
        print("  警告：fx/fy=%.3f 偏离 1 太多，真实相机几乎不可能这样，标定可能有问题"
              % (fx / fy), flush=True)

    data = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            data = {}
    data.setdefault("cameras", {})[role] = {
        "resolution": [int(width), int(height)],
        "camera_matrix": camera_matrix.tolist(),
        "distortion": distortion.reshape(-1).tolist(),
        "rms_px": float(rms),
        "views": int(views),
        "free_k3": bool(info.get("free_k3", False)),
        "sigma_intrinsics": (None if info.get("std_intrinsics") is None
                             else np.asarray(info["std_intrinsics"]).reshape(-1).tolist()),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)

    # 给一个明确的 PASS/FAIL，避免"数字看着差不多"就用下去。
    problems = []
    if rms > 0.6:
        problems.append("RMS %.2f px > 0.6（运动模糊或标定板不平）" % rms)
    if std is not None and len(std) >= 4 and fx > 0 and std[0] / fx > 0.002:
        problems.append("σ(fx)/fx = %.2f%% > 0.2%%" % (100.0 * std[0] / fx))
    if abs(fx / fy - 1.0) > 0.01:
        problems.append("fx/fy = %.4f 偏离 1 超过 1%%" % (fx / fy))
    if views < 20:
        problems.append("只有 %d 张视图，建议 25~40 张" % views)
    if problems:
        print("结论：【未达标】这份内参只能当参考，别拿去算毫米级位姿。原因：", flush=True)
        for item in problems:
            print("    - %s" % item, flush=True)
        print("    最常见的原因依次是：曝光太长导致运动模糊（房间太暗）> 标定板不平"
              "> 视图姿态不够多样", flush=True)
    else:
        print("结论：【达标】RMS、焦距不确定度、fx/fy 都在可接受范围。", flush=True)
    print("已写入 %s" % out_path, flush=True)


def views_dir(role):
    return os.path.join(ROOT, "tools", "calib_views", role)


def load_views(role):
    """从磁盘加载已采集的视图，用于 --from-views 重新解算。"""
    folder = views_dir(role)
    paths = sorted(glob.glob(os.path.join(folder, "view_*.npz")))
    object_pool, image_pool = [], []
    for path in paths:
        data = np.load(path)
        object_pool.append(data["obj"])
        image_pool.append(data["img"])
    return object_pool, image_pool


def main():
    parser = argparse.ArgumentParser(description="Charuco 内参标定")
    parser.add_argument("--role", default="", help="cameras.json 里的角色名，如 side / top")
    parser.add_argument("--camera", type=int, default=None, help="直接指定 DSHOW 索引（不推荐）")
    parser.add_argument("--size", default="1280,720", help="必须和实际识别时用的分辨率一致")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--auto", action="store_true", help="自动抓拍（板子摆好就抓）")
    parser.add_argument("--headless", action="store_true", help="不开窗口，配合 --auto 一人可操作")
    parser.add_argument("--seconds", type=float, default=70.0, help="headless 模式采集时长")
    parser.add_argument("--min-views", type=int, default=15)
    parser.add_argument("--board", default=BOARD_JSON)
    parser.add_argument("--out", default=OUT_JSON)
    parser.add_argument("--from-views", action="store_true",
                        help="不采集，直接用 tools/calib_views/<role>/ 里已存的视图重新解算")
    args = parser.parse_args()

    if not args.role and args.camera is None:
        parser.error("必须给 --role 或 --camera")

    meta = load_board_meta(args.board)
    board = make_board(meta)
    detector = cv2.aruco.CharucoDetector(board)
    size = tuple(int(v) for v in args.size.split(","))

    if args.from_views:
        role = args.role or "cam"
        object_pool, image_pool = load_views(role)
        if len(object_pool) < 3:
            raise SystemExit("%s 里只有 %d 个视图，不够解算"
                             % (views_dir(role), len(object_pool)))
        print("从 %s 载入 %d 个视图，重新解算 ..." % (views_dir(role), len(object_pool)), flush=True)
        rms, camera_matrix, distortion, per_view, info = solve(
            board, object_pool, image_pool, size)
        report(role, size[0], size[1], rms, camera_matrix, distortion,
               per_view, len(object_pool), args.out, info)
        return

    import cameras as camera_tools
    if args.role:
        index = camera_tools.resolve(args.role)
        print("角色 %s -> DSHOW 索引 %d" % (args.role, index), flush=True)
    else:
        index = args.camera

    cap, frame = camera_tools.open_camera(index, size[0], size[1], args.fourcc, args.fps)
    if cap is None:
        raise SystemExit("打不开相机 %d" % index)
    height, width = frame.shape[:2]
    print("相机 %d: %dx%d" % (index, width, height), flush=True)
    if (width, height) != size:
        print("  注意：目标 %dx%d 没协商成功，标定值只对 %dx%d 有效"
              % (*size, width, height), flush=True)

    role = args.role or ("cam%d" % index)
    collector = Collector(save_dir=views_dir(role))
    auto = args.auto or args.headless
    start = time.time()
    deadline = start + args.seconds if args.headless else None
    object_points = board.getChessboardCorners()
    finish = False
    last_progress = 0.0

    print("开始采集：%s" % ("拿起标定板，在各个角度【停稳】再换下一个姿势，直到提示完成"
                          if args.headless else "SPACE=抓拍 S=求解 R=清空 Q=退出"), flush=True)

    previous = {}
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = detector.detectBoard(gray)
        count = 0 if ids is None else int(len(ids))
        motion = frame_motion(corners, ids, previous)
        # 只在有检测的帧更新参考帧：某帧漏检就清空 previous 的话，
        # 下一帧的 motion 会是 None，静止闸门就被绕过去了。
        if ids is not None:
            previous = remember_corners(corners, ids)

        if auto and count > 0 and motion is not None:
            if collector.offer(corners, ids, object_points, motion):
                print("  抓拍 %2d: %d 角点，位移 %.2f px"
                      % (len(collector), count, motion), flush=True)

        if not args.headless:
            view = frame.copy()
            if count:
                cv2.aruco.drawDetectedCornersCharuco(view, corners, ids, (0, 255, 0))
            moving = "" if motion is None else ("  位移 %.2f px" % motion)
            cv2.putText(view, "corners %d  captured %d/%d%s   SPACE grab  S solve  R reset  Q quit"
                        % (count, len(collector), args.min_views, moving),
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                collector = Collector(save_dir=views_dir(role))
                print("已清空", flush=True)
            if key == 32 and count >= 8:
                if collector.offer(corners, ids, object_points, motion):
                    print("  抓拍 %2d: %d 角点" % (len(collector), count), flush=True)
            if key in (ord("s"), ord("S"), 13, 10):
                finish = True
        else:
            now = time.time()
            if now - last_progress >= 1.0:
                last_progress = now
                print("  已用 %2.0fs / 剩余 %2.0fs ｜ 已抓 %2d 张 ｜ 角点 %2d ｜ 位移 %5s px"
                      " ｜ 因移动丢弃 %d 因重复丢弃 %d"
                      % (now - start, max(0.0, deadline - now), len(collector), count,
                         "  -  " if motion is None else "%4.2f" % motion,
                         collector.rejected_motion, collector.rejected_dup),
                      flush=True)

        if deadline is not None and time.time() >= deadline:
            finish = True
        if len(collector) >= collector.max_views:
            print("", flush=True)
            print("已抓满 %d 张，提前结束" % len(collector), flush=True)
            finish = True

        if finish:
            if len(collector) < args.min_views:
                print("", flush=True)
                print("只有 %d 张，至少要 %d 张。继续采集，或按 Ctrl-C 放弃"
                      % (len(collector), args.min_views), flush=True)
                if deadline is not None:
                    deadline = time.time() + 45.0
                finish = False
                continue
            break

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()

    if len(collector) < args.min_views:
        raise SystemExit("采集张数不足（%d < %d），没有标定" % (len(collector), args.min_views))

    print("", flush=True)
    print("正在求解 %d 张视图 ..." % len(collector), flush=True)
    rms, camera_matrix, distortion, per_view, info = solve(
        board, collector.object_pool, collector.image_pool, (width, height))
    report(role, width, height, rms, camera_matrix, distortion, per_view, len(collector),
           args.out, info)
    print("  视图已存 %s（求解失败也能用 --from-views 重算）" % views_dir(role), flush=True)
    print("下一步：python tools/measure_repeatability.py --camera %d --intrinsics %s"
          % (index, args.out), flush=True)


if __name__ == "__main__":
    main()
