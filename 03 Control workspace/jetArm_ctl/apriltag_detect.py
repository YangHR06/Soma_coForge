#!/usr/bin/env python3
# coding: utf-8
"""用两台 USB Orbbec Astra Pro 识别 tag36h11，并在本地窗口显示。

这台电脑上的相机序号：
    0  笔记本自带的 HP True Vision
    1、2  两台 Astra Pro

默认打开 1 和 2。id 10、id 11 分别是两台相机的固定标定标志，位姿写在 calibration.json。
其余标签会换算成该世界坐标系里的点，画在可以转动的三维窗口中。

运行:
    python apriltag_detect.py
左键旋转，右键平移，滚轮缩放，R 复位，Q 或 Esc 结束。
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
from pupil_apriltags import Detector


WINDOW = "AprilTag 3D"
ROOT = os.path.dirname(os.path.abspath(__file__))
LOCK_FRAMES = 15
CAMERA_COLOR = {1: (255, 196, 64), 2: (64, 176, 255)}
CALIB_COLOR = (210, 90, 255)
AXIS_COLORS = ((40, 40, 230), (70, 200, 70), (230, 150, 40))


def rotation_to_rpy(rotation):
    """旋转矩阵转 roll/pitch/yaw（弧度），ZYX 顺序。"""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        roll = math.atan2(r[2, 1], r[2, 2])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def rpy_deg_to_rotation(rpy_deg):
    """roll/pitch/yaw（度）转旋转矩阵，ZYX 顺序。"""
    roll, pitch, yaw = (math.radians(float(value)) for value in rpy_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def rotation_angle_deg(first, second):
    relative = np.asarray(first, np.float64).T @ np.asarray(second, np.float64)
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def camera_in_world(marker_rotation, marker_position, tag_rotation, tag_position):
    """由标定标志的世界位姿和它在相机中的位姿，求相机在世界中的位姿。"""
    rotation_tag_camera = tag_rotation.T
    position_tag_camera = -tag_rotation.T @ tag_position
    rotation = marker_rotation @ rotation_tag_camera
    position = marker_rotation @ position_tag_camera + marker_position
    return rotation, position


def average_poses(samples):
    rotations = np.mean([item[0] for item in samples], axis=0)
    u, _, vt = np.linalg.svd(rotations)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    position = np.mean([item[1] for item in samples], axis=0)
    return rotation, position


class Marker:
    def __init__(self, tag_id, camera, position, rpy_deg):
        self.tag_id = int(tag_id)
        self.camera = int(camera)
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.rpy_deg = [float(value) for value in rpy_deg]
        self.rotation = rpy_deg_to_rotation(self.rpy_deg)


def load_calibration(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    drift_warn_px = float(data.get("drift_warn_px", 8.0))
    markers = {}
    for item in data["markers"]:
        marker = Marker(item["id"], item["camera"], item["position_m"], item["rpy_deg"])
        if marker.camera in markers:
            raise ValueError("camera %d 配置了多个标定标志" % marker.camera)
        markers[marker.camera] = marker
    return markers, drift_warn_px


class OrbitScene:
    """正交投影的三维坐标系。左键旋转，右键平移，滚轮缩放。"""

    def __init__(self):
        self.yaw = 0.9
        self.pitch = 0.62
        self.scale = 700.0
        self.pan = np.zeros(2, np.float64)
        self.center = np.zeros(3, np.float64)
        self.drag = None
        self.last = (0, 0)
        self.fitted = False
        self.user_moved = False
        self.width = 1100
        self.height = 780
        self.font = self._load_font(20)
        self.font_small = self._load_font(16)

    def _load_font(self, size):
        try:
            from PIL import ImageFont
        except ImportError:
            return None
        for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        return None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = "rot"
            self.last = (x, y)
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            self.drag = "pan"
            self.last = (x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self.drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            dx = x - self.last[0]
            dy = y - self.last[1]
            self.last = (x, y)
            self.user_moved = True
            if self.drag == "rot":
                self.yaw -= dx * 0.008
                self.pitch = float(np.clip(self.pitch - dy * 0.008, -1.45, 1.45))
            else:
                self.pan[0] += dx
                self.pan[1] += dy
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = cv2.getMouseWheelDelta(flags)
            self.user_moved = True
            self.scale *= 1.12 if delta > 0 else 1.0 / 1.12
            self.scale = float(np.clip(self.scale, 40.0, 8000.0))

    def reset(self, points):
        self.yaw = 0.9
        self.pitch = 0.62
        self.pan[:] = 0.0
        self.user_moved = False
        self.fitted = False
        self.fit(points)

    def fit(self, points):
        if self.fitted or self.user_moved or len(points) < 3:
            return
        positions = np.stack([item["position"] for item in points])
        self.center = positions.mean(axis=0)
        radius = float(np.max(np.linalg.norm(positions - self.center, axis=1)))
        radius = max(radius, 0.08)
        self.scale = 0.36 * min(self.width, self.height) / radius
        self.fitted = True

    def basis(self):
        cosine = math.cos(self.pitch)
        eye = np.array([
            cosine * math.cos(self.yaw),
            cosine * math.sin(self.yaw),
            math.sin(self.pitch),
        ], np.float64)
        up_ref = np.array([0.0, 0.0, 1.0])
        if abs(float(eye[2])) > 0.95:
            up_ref = np.array([0.0, 1.0, 0.0])
        right = np.cross(up_ref, eye)
        right /= np.linalg.norm(right)
        up = np.cross(eye, right)
        return right, up, eye

    def project(self, point, right, up, eye):
        relative = np.asarray(point, np.float64).reshape(3) - self.center
        sx = self.width * 0.5 + self.pan[0] + float(np.dot(relative, right)) * self.scale
        sy = self.height * 0.5 + self.pan[1] - float(np.dot(relative, up)) * self.scale
        depth = float(np.dot(relative, eye))
        return int(round(sx)), int(round(sy)), depth

    def render(self, points, notices):
        self.fit(points)
        image = np.full((self.height, self.width, 3), (22, 24, 28), np.uint8)
        right, up, eye = self.basis()
        span = 0.3
        if points:
            positions = np.stack([item["position"] for item in points])
            span = max(0.25, float(np.max(np.abs(positions))) * 1.25)
        self._draw_ground(image, right, up, eye, span)
        self._draw_grid(image, right, up, eye, span)
        self._draw_drops(image, points, right, up, eye)
        self._draw_axes(image, right, up, eye, np.zeros(3), min(0.22, span * 0.55), 2, "X", "Y", "Z")
        ordered = []
        for item in points:
            _, _, depth = self.project(item["position"], right, up, eye)
            ordered.append((depth, item))
        ordered.sort(key=lambda pair: pair[0])
        for _, item in ordered:
            self._draw_tag(image, item, right, up, eye)
        self._draw_overlay(image, points, notices, right, up, eye, span)
        return image

    def _draw_ground(self, image, right, up, eye, span):
        corners = ((-span, -span, 0.0), (span, -span, 0.0), (span, span, 0.0), (-span, span, 0.0))
        pixels = np.array([self.project(point, right, up, eye)[:2] for point in corners], np.int32)
        above = float(eye[2]) >= 0.0
        color = (58, 86, 62) if above else (34, 32, 30)
        cv2.fillConvexPoly(image, pixels, color, cv2.LINE_AA)
        rim = (120, 160, 110) if above else (70, 68, 64)
        cv2.polylines(image, [pixels], True, rim, 2, cv2.LINE_AA)

    def _draw_drops(self, image, points, right, up, eye):
        for item in points:
            x, y, z = (float(value) for value in item["position"])
            foot = (x, y, 0.0)
            self._line(image, item["position"], foot, (96, 108, 96), right, up, eye, 1)
            px, py, _ = self.project(foot, right, up, eye)
            cv2.circle(image, (px, py), 3, (140, 168, 130), -1, cv2.LINE_AA)

    def _draw_grid(self, image, right, up, eye, span):
        step = 0.05 if span < 0.45 else 0.1
        count = int(span / step)
        for index in range(-count, count + 1):
            value = index * step
            color = (150, 176, 150) if index == 0 else (96, 118, 100)
            self._line(image, (value, -span, 0.0), (value, span, 0.0), color, right, up, eye, 1)
            self._line(image, (-span, value, 0.0), (span, value, 0.0), color, right, up, eye, 1)

    def _draw_axes(self, image, right, up, eye, origin, length, thickness, x_name, y_name, z_name):
        origin = np.asarray(origin, np.float64)
        tips = (origin + np.array([length, 0.0, 0.0]), origin + np.array([0.0, length, 0.0]), origin + np.array([0.0, 0.0, length * 1.8]))
        names = (x_name, y_name, z_name)
        widths = (thickness, thickness, thickness + 2)
        for tip, color, name, width in zip(tips, AXIS_COLORS, names, widths):
            start = self.project(origin, right, up, eye)
            end = self.project(tip, right, up, eye)
            cv2.arrowedLine(image, start[:2], end[:2], color, width, cv2.LINE_AA, tipLength=0.16)
            cv2.putText(image, name, (end[0] + 4, end[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    def _draw_tag(self, image, item, right, up, eye):
        position = item["position"]
        rotation = item["rotation"]
        length = 0.03
        for axis in range(3):
            tip = position + rotation[:, axis] * length
            self._line(image, position, tip, AXIS_COLORS[axis], right, up, eye, 2)
        center = self.project(position, right, up, eye)
        color = CALIB_COLOR if item["calib"] else CAMERA_COLOR.get(item["camera"], (220, 220, 220))
        radius = 8 if item["calib"] else 6
        cv2.circle(image, center[:2], radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, center[:2], radius, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(
            image, "id%d" % item["id"], (center[0] + 10, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )

    def _line(self, image, start, end, color, right, up, eye, thickness):
        p0 = self.project(start, right, up, eye)
        p1 = self.project(end, right, up, eye)
        cv2.line(image, p0[:2], p1[:2], color, thickness, cv2.LINE_AA)

    def _draw_overlay(self, image, points, notices, right, up, eye, span):
        looking_down = float(eye[2]) >= 0.0
        ground_hint = "正在从上方看：绿色是地面，蓝色箭头朝上" if looking_down else "正在从下方看：深色是地面背面，蓝色箭头朝上"
        lines = ["左键旋转    右键平移    滚轮缩放    R 复位    Q 退出", ground_hint]
        counts = {}
        for item in points:
            counts[item["camera"]] = counts.get(item["camera"], 0) + 1
        if counts:
            lines.append("  ".join("camera %d：%d 个点" % (index, counts[index]) for index in sorted(counts)))
        else:
            lines.append("等待识别标签")
        if self.font is None:
            for index, text in enumerate(lines):
                cv2.putText(image, text, (16, 28 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            for index, text in enumerate(notices):
                cv2.putText(image, text, (16, self.height - 36 - index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 180, 255), 1, cv2.LINE_AA)
            return
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for index, text in enumerate(lines):
            draw.text((16, 12 + index * 26), text, font=self.font if index == 0 else self.font_small, fill=(232, 232, 232))
        for index, text in enumerate(notices):
            draw.text((16, self.height - 40 - index * 26), text, font=self.font_small, fill=(255, 196, 96))
        z_length = min(0.22, span * 0.55) * 1.8
        zx, zy, _ = self.project((0.0, 0.0, z_length), right, up, eye)
        gx, gy, _ = self.project((span * 0.45, -span * 0.55, 0.0), right, up, eye)
        draw.text((zx + 14, zy - 6), "上", font=self.font, fill=(90, 175, 245))
        draw.text((gx, gy), "地", font=self.font, fill=(210, 230, 190))
        image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class CameraSlot:
    def __init__(self, index, family):
        self.index = index
        self.device = "camera %d" % index
        self.camera_params = None
        self.last_log = 0.0
        self.last_drift_log = 0.0
        self.cap = None
        self.marker = None
        self.lock_samples = []
        self.extrinsic = None
        self.extrinsic_locked = False
        self.calib_center = None
        self.calib_drift = None
        self.detector = Detector(
            families=family,
            nthreads=2,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0,
        )

    def open(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("打不开相机 %d" % self.index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap = cap

    def read(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class AprilTagApp:
    def __init__(self, args):
        self.tag_family = args.family
        self.tag_size = args.tag_size
        self.camera_fx = args.fx
        self.camera_fy = args.fy
        self.running = True
        self.cameras = [CameraSlot(index, self.tag_family) for index in args.cameras]
        self.scene = OrbitScene()
        self.cloud = {}
        self.markers, self.drift_warn_px = load_calibration(args.calibration)
        for cam in self.cameras:
            cam.marker = self.markers.get(cam.index)
            if cam.marker is None:
                print("%s 没有配置标定标志" % cam.device, flush=True)
                continue
            position = cam.marker.position
            print(
                "%s 标定标志 id %d，世界坐标 (%.3f, %.3f, %.3f) m，姿态 (%.1f, %.1f, %.1f) °"
                % (cam.device, cam.marker.tag_id, position[0], position[1], position[2], *cam.marker.rpy_deg),
                flush=True,
            )

    def open_cameras(self):
        for cam in self.cameras:
            print("正在打开 %s ..." % cam.device, flush=True)
            cam.open()
            print("已打开 %s" % cam.device, flush=True)

    def close(self):
        self.running = False
        for cam in self.cameras:
            cam.close()
        cv2.destroyAllWindows()

    def _set_intrinsics(self, cam, image):
        height, width = image.shape[:2]
        fx = self.camera_fx if self.camera_fx > 0 else float(width)
        fy = self.camera_fy if self.camera_fy > 0 else float(height)
        cx = width / 2.0
        cy = height / 2.0
        cam.camera_params = (fx, fy, cx, cy)
        print("%s %dx%d，近似内参 fx=%.1f fy=%.1f" % (cam.device, width, height, fx, fy), flush=True)

    def capture_loop(self, frame_limit=0, show=True):
        counts = [0] * len(self.cameras)
        window_start = time.time()
        seen = [0] * len(self.cameras)
        if show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, self.scene.width, self.scene.height)
            cv2.setMouseCallback(WINDOW, self.scene.on_mouse)
        while self.running:
            for index, cam in enumerate(self.cameras):
                if not self.running:
                    break
                if frame_limit and seen[index] >= frame_limit:
                    continue
                frame = cam.read()
                if frame is None:
                    continue
                if cam.camera_params is None:
                    self._set_intrinsics(cam, frame)
                self.process(cam, frame)
                counts[index] += 1
                seen[index] += 1
            if show:
                for _ in range(4):
                    if not self.running:
                        break
                    self._show()
            if frame_limit and all(item >= frame_limit for item in seen):
                break
            now = time.time()
            if now - window_start >= 2.0:
                elapsed = now - window_start
                text = "  ".join(
                    "%s %.1fHz" % (cam.device, counts[i] / elapsed)
                    for i, cam in enumerate(self.cameras)
                )
                print(text, flush=True)
                counts = [0] * len(self.cameras)
                window_start = now

    def process(self, cam, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tags = cam.detector.detect(
            gray,
            estimate_tag_pose=cam.camera_params is not None,
            camera_params=cam.camera_params,
            tag_size=self.tag_size if cam.camera_params is not None else None,
        )
        tags = sorted(
            (tag for tag in tags if int(tag.hamming) == 0),
            key=lambda tag: tag.tag_id,
        )

        calib_tag = None
        if cam.marker is not None:
            for tag in tags:
                if int(tag.tag_id) == cam.marker.tag_id and tag.pose_t is not None and tag.pose_R is not None:
                    calib_tag = tag
                    break
            if calib_tag is not None:
                self.update_calibration(cam, calib_tag)

        lines = []
        now = time.time()
        for tag in tags:
            cx, cy = tag.center
            margin = float(tag.decision_margin)
            is_calib = cam.marker is not None and int(tag.tag_id) == cam.marker.tag_id
            if tag.pose_t is None or tag.pose_R is None:
                lines.append("id=%d center=(%.0f,%.0f) 等待相机内参" % (tag.tag_id, cx, cy))
                continue
            translation = np.asarray(tag.pose_t, dtype=np.float64).reshape(3)
            rotation = np.asarray(tag.pose_R, dtype=np.float64).reshape(3, 3)
            roll, pitch, yaw = rotation_to_rpy(rotation)
            rpy_deg = [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
            world = self.world_pose(cam, rotation, translation)
            line = (
                "id=%d center=(%.0f,%.0f) t=(%.3f, %.3f, %.3f)m rpy=(%.1f, %.1f, %.1f)deg margin=%.0f"
                % (tag.tag_id, cx, cy, translation[0], translation[1], translation[2],
                   rpy_deg[0], rpy_deg[1], rpy_deg[2], margin)
            )
            if world is not None:
                position = world[1]
                line += " world=(%.3f, %.3f, %.3f)" % (position[0], position[1], position[2])
                self.cloud[(cam.index, int(tag.tag_id))] = {
                    "position": position,
                    "rotation": world[0],
                    "calib": is_calib,
                    "camera": cam.index,
                    "id": int(tag.tag_id),
                    "time": now,
                }
            if is_calib:
                line += " [calib]"
            lines.append(line)

        now = time.time()
        if lines and now - cam.last_log > 1.0:
            cam.last_log = now
            print("%s 识别到 %d 个: %s" % (cam.device, len(lines), " | ".join(lines)), flush=True)

    def update_calibration(self, cam, tag):
        """用固定标志求相机外参。画面位置理论上不变，偏移过大时提示。"""
        translation = np.asarray(tag.pose_t, np.float64).reshape(3)
        rotation = np.asarray(tag.pose_R, np.float64).reshape(3, 3)
        center = np.asarray(tag.center, np.float64).reshape(2)
        if cam.extrinsic_locked:
            drift = float(np.linalg.norm(center - cam.calib_center))
            cam.calib_drift = drift
            now = time.time()
            if drift > self.drift_warn_px and now - cam.last_drift_log > 1.0:
                cam.last_drift_log = now
                print(
                    "%s 标定标志 id %d 像素偏移 %.1f px，理论上不应移动"
                    % (cam.device, cam.marker.tag_id, drift),
                    flush=True,
                )
            return

        world_rotation, world_position = camera_in_world(
            cam.marker.rotation, cam.marker.position, rotation, translation,
        )
        if cam.lock_samples:
            first_rotation = cam.lock_samples[0][3]
            first_center = cam.lock_samples[0][2]
            angle = rotation_angle_deg(first_rotation, rotation)
            jump = float(np.linalg.norm(center - first_center))
            if angle > 20.0 or jump > self.drift_warn_px:
                return
        cam.lock_samples.append((world_rotation, world_position, center, rotation))
        cam.extrinsic = (world_rotation, world_position)
        cam.calib_drift = 0.0 if len(cam.lock_samples) == 1 else float(
            np.linalg.norm(center - cam.lock_samples[0][2])
        )
        if len(cam.lock_samples) < LOCK_FRAMES:
            return
        cam.extrinsic = average_poses(cam.lock_samples)
        cam.calib_center = np.mean([item[2] for item in cam.lock_samples], axis=0)
        cam.extrinsic_locked = True
        cam.calib_drift = 0.0
        position = cam.marker.position
        print(
            "%s 标定标志 id %d 已锁定，参考像素 (%.0f, %.0f)，世界坐标 (%.3f, %.3f, %.3f) m"
            % (cam.device, cam.marker.tag_id, cam.calib_center[0], cam.calib_center[1],
               position[0], position[1], position[2]),
            flush=True,
        )

    def world_pose(self, cam, rotation, translation):
        if cam.extrinsic is None:
            return None
        rotation_wc, position_wc = cam.extrinsic
        return rotation_wc @ rotation, rotation_wc @ translation + position_wc

    def _notices(self):
        markers = [cam.marker for cam in self.cameras if cam.marker is not None]
        if len(markers) < 2:
            return []
        same_position = np.linalg.norm(markers[0].position - markers[1].position) < 1e-4
        same_rotation = rotation_angle_deg(markers[0].rotation, markers[1].rotation) < 1.0
        if same_position and same_rotation:
            return ["两台相机还没有对齐：在 calibration.json 里填写 id 10 和 id 11 各自的世界位姿"]
        return []

    def _show(self):
        now = time.time()
        points = [item for item in self.cloud.values() if now - item["time"] < 0.6]
        image = self.scene.render(points, self._notices())
        cv2.imshow(WINDOW, image)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            self.running = False
            return
        if key in (ord("r"), ord("R")):
            self.scene.reset(points)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self.running = False


def parse_args():
    parser = argparse.ArgumentParser(description="识别两台 Astra Pro 上的 tag36h11")
    parser.add_argument("--cameras", default="1,2", help="相机序号，逗号分隔。0 是笔记本摄像头")
    parser.add_argument("--family", default="tag36h11")
    parser.add_argument("--tag-size", type=float, default=0.025, help="标签边长，米")
    parser.add_argument("--fx", type=float, default=0.0, help="焦距 fx，像素。0 表示用画面宽度近似")
    parser.add_argument("--fy", type=float, default=0.0, help="焦距 fy，像素。0 表示用画面高度近似")
    parser.add_argument(
        "--calibration",
        default=os.path.join(ROOT, "calibration.json"),
        help="标定标志的世界坐标配置",
    )
    parser.add_argument("--once", action="store_true", help="每路相机识别几帧后退出，不打开窗口")
    parser.add_argument("--frames", type=int, default=3, help="和 --once 一起用，每路相机的帧数")
    args = parser.parse_args()
    args.cameras = [int(item.strip()) for item in args.cameras.split(",") if item.strip()]
    if not args.cameras:
        parser.error("至少指定一个相机序号")
    return args


def main():
    args = parse_args()
    app = AprilTagApp(args)
    try:
        app.open_cameras()
        if not args.once:
            print("三维窗口已打开。左键旋转，右键平移，滚轮缩放，R 复位，Q 或 Esc 结束", flush=True)
        app.capture_loop(frame_limit=args.frames if args.once else 0, show=not args.once)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
