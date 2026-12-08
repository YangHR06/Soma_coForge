#!/usr/bin/env python3
# coding: utf-8
"""选择一个摄像头，弹出实时画面，标出其中的 tag36h11，并显示位姿。

运行:
    python camera_preview.py

在选择窗口里点击某一路，或按对应数字键。
预览窗口里按 B 返回选择，按 Q 或 Esc 结束。
"""
import math
import os

import cv2
import numpy as np
from pupil_apriltags import Detector


CHOOSER = "选择摄像头"
PREVIEW = "摄像头画面"
MAX_INDEX = 8
THUMB_W, THUMB_H = 400, 300
TAG_SIZE = 0.025
AXIS_COLORS = ((40, 40, 230), (70, 200, 70), (230, 150, 40))


def load_font(size):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return None


FONT = load_font(22)
FONT_SMALL = load_font(18)


def draw_text(image, text, origin, font, color):
    if font is None:
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(origin, text, font=font, fill=(color[2], color[1], color[0]))
    image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def open_capture(index):
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def show_message(text):
    image = np.full((240, 720, 3), (24, 26, 30), np.uint8)
    draw_text(image, text, (24, 100), FONT, (230, 230, 230))
    cv2.imshow(CHOOSER, image)
    cv2.waitKey(1)


def scan_cameras():
    found = []
    cv2.namedWindow(CHOOSER, cv2.WINDOW_NORMAL)
    for index in range(MAX_INDEX):
        show_message("正在查找摄像头 %d ..." % index)
        cap = open_capture(index)
        if cap is None:
            continue
        frame = read_frame(cap)
        cap.release()
        if frame is None:
            continue
        found.append({"index": index, "thumb": frame.copy()})
        print("找到摄像头 %d，画面 %dx%d" % (index, frame.shape[1], frame.shape[0]), flush=True)
    return found


def render_chooser(cameras):
    if not cameras:
        image = np.full((240, 720, 3), (24, 26, 30), np.uint8)
        draw_text(image, "没有找到摄像头，按 Q 退出", (24, 100), FONT, (230, 230, 230))
        return image, []
    columns = 2
    rows = (len(cameras) + columns - 1) // columns
    gap = 16
    header = 56
    width = gap + columns * (THUMB_W + gap)
    height = header + gap + rows * (THUMB_H + 36 + gap)
    image = np.full((height, width, 3), (24, 26, 30), np.uint8)
    draw_text(image, "点击画面，或按数字键选择摄像头", (gap, 16), FONT, (232, 232, 232))
    rects = []
    for item_index, camera in enumerate(cameras):
        row, column = divmod(item_index, columns)
        x = gap + column * (THUMB_W + gap)
        y = header + row * (THUMB_H + 36 + gap)
        thumb = cv2.resize(camera["thumb"], (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        image[y:y + THUMB_H, x:x + THUMB_W] = thumb
        cv2.rectangle(image, (x, y), (x + THUMB_W - 1, y + THUMB_H - 1), (90, 96, 104), 1)
        label = "摄像头 %d" % camera["index"]
        draw_text(image, label, (x, y + THUMB_H + 6), FONT_SMALL, (220, 220, 220))
        rects.append((x, y, x + THUMB_W, y + THUMB_H, camera["index"]))
    return image, rects


def choose_camera(cameras):
    selected = {"index": None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x0, y0, x1, y1, index in param["rects"]:
            if x0 <= x < x1 and y0 <= y < y1:
                selected["index"] = index
                return

    state = {"rects": []}
    cv2.setMouseCallback(CHOOSER, on_mouse, state)
    while True:
        image, rects = render_chooser(cameras)
        state["rects"] = rects
        cv2.imshow(CHOOSER, image)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return None
        if ord("0") <= key <= ord("9"):
            index = key - ord("0")
            if any(camera["index"] == index for camera in cameras):
                return index
        if selected["index"] is not None:
            return selected["index"]
        if cv2.getWindowProperty(CHOOSER, cv2.WND_PROP_VISIBLE) < 1:
            return None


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


def camera_params_of(frame):
    height, width = frame.shape[:2]
    return float(width), float(height), width / 2.0, height / 2.0


def project_point(point, camera_params):
    fx, fy, cx, cy = camera_params
    x, y, z = np.asarray(point, np.float64).reshape(3)
    if z <= 1e-6:
        return None
    return int(round(fx * x / z + cx)), int(round(fy * y / z + cy))


def tag_pose(tag):
    if tag.pose_t is None or tag.pose_R is None:
        return None
    translation = np.asarray(tag.pose_t, np.float64).reshape(3)
    rotation = np.asarray(tag.pose_R, np.float64).reshape(3, 3)
    roll, pitch, yaw = rotation_to_rpy(rotation)
    rpy_deg = (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))
    return translation, rotation, rpy_deg


def draw_pose_axes(frame, tag, camera_params):
    pose = tag_pose(tag)
    if pose is None:
        return
    translation, rotation, _ = pose
    origin = project_point(translation, camera_params)
    if origin is None:
        return
    length = TAG_SIZE * 0.9
    for axis, color in enumerate(AXIS_COLORS):
        tip = project_point(translation + rotation[:, axis] * length, camera_params)
        if tip is None:
            continue
        cv2.arrowedLine(frame, origin, tip, color, 2, cv2.LINE_AA, tipLength=0.25)


def pose_lines(tags):
    lines = ["位姿在相机坐标系：X 右，Y 下，Z 前"]
    if not tags:
        lines.append("画面中没有标签")
        return lines
    for tag in tags:
        pose = tag_pose(tag)
        lines.append("id %d" % int(tag.tag_id))
        if pose is None:
            lines.append("位姿计算中")
        else:
            translation, _, rpy_deg = pose
            lines.append("位置 %.3f, %.3f, %.3f m" % tuple(translation))
            lines.append("姿态 %.1f, %.1f, %.1f °" % rpy_deg)
        lines.append("")
    return lines


def compose_view(frame, tags, status):
    lines = [status, ""] + pose_lines(tags)
    line_height = 24
    panel_width = 390
    panel_height = max(frame.shape[0], 16 + len(lines) * line_height)
    panel = np.full((panel_height, panel_width, 3), (28, 31, 36), np.uint8)
    if FONT_SMALL is None:
        for index, text in enumerate(lines):
            cv2.putText(panel, text, (12, 28 + index * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    else:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for index, text in enumerate(lines):
            fill = (140, 190, 255) if index == 0 else (230, 230, 230)
            draw.text((12, 10 + index * line_height), text, font=FONT_SMALL, fill=fill)
        panel = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    if frame.shape[0] < panel_height:
        extra = np.full((panel_height - frame.shape[0], frame.shape[1], 3), (22, 24, 28), np.uint8)
        frame = np.vstack([frame, extra])
    return np.hstack([frame, panel])


def tag_color(tag_id):
    palette = (
        (80, 220, 255),
        (255, 180, 60),
        (80, 220, 120),
        (220, 100, 255),
        (80, 140, 255),
        (255, 220, 80),
        (180, 255, 80),
        (255, 120, 160),
    )
    return palette[int(tag_id) % len(palette)]


def draw_tags(frame, tags):
    for tag in tags:
        corners = np.asarray(tag.corners, np.int32).reshape(4, 2)
        color = tag_color(tag.tag_id)
        cv2.polylines(frame, [corners], True, color, 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(corners[0]), 5, (255, 255, 255), -1, cv2.LINE_AA)
        label = "id %d" % int(tag.tag_id)
        x = int(corners[0][0])
        y = int(corners[0][1]) - 8
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(height + 4, y)
        cv2.rectangle(frame, (x, y - height - 4), (x + width + 6, y + baseline), color, -1)
        cv2.putText(frame, label, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        draw_pose_axes(frame, tag, camera_params_of(frame))
    return frame


def preview(index, detector):
    cap = open_capture(index)
    if cap is None:
        print("打不开摄像头 %d" % index, flush=True)
        return True
    window = "%s %d" % (PREVIEW, index)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print("正在显示摄像头 %d" % index, flush=True)
    back = True
    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            params = camera_params_of(frame)
            tags = detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=params,
                tag_size=TAG_SIZE,
            )
            tags = sorted((tag for tag in tags if int(tag.hamming) == 0), key=lambda tag: tag.tag_id)
            draw_tags(frame, tags)
            status = "摄像头 %d    %d 个标签    B 返回    Q 退出" % (index, len(tags))
            view = compose_view(frame, tags, status)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                back = False
                break
            if key in (ord("b"), ord("B")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                back = False
                break
    finally:
        cap.release()
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass
    return back


def main():
    detector = Detector(
        families="tag36h11",
        nthreads=2,
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0,
    )
    cameras = scan_cameras()
    if not cameras:
        print("没有找到摄像头", flush=True)
    while cameras:
        index = choose_camera(cameras)
        if index is None:
            break
        cv2.destroyWindow(CHOOSER)
        if not preview(index, detector):
            break
        cv2.namedWindow(CHOOSER, cv2.WINDOW_NORMAL)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
