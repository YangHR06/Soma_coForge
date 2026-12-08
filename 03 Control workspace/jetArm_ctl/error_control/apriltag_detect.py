#!/usr/bin/env python3
# coding: utf-8
"""用两台 USB Orbbec Astra Pro 同时识别 tag36h11。

默认打开 /dev/video0 和 /dev/video2，不使用车上自带的 depth_cam。
启动后打开 http://<本机IP>:8090。页面只给出两张相机坐标系图，标出标签的位置和姿态，不传实时视频。

运行:
    python3 /home/ubuntu/error_control/apriltag_detect.py
    python3 /home/ubuntu/error_control/apriltag_detect.py --ros-args -p video_devices:=/dev/video0,/dev/video2
"""
import fcntl
import json
import math
import mmap
import os
import select
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from apriltag_msgs.msg import AprilTagDetection, AprilTagDetectionArray
from cv_bridge import CvBridge
from dt_apriltags import Detector
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header


def rotation_to_quaternion(rotation):
    """旋转矩阵转四元数，返回 (x, y, z, w)。"""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return x, y, z, w


PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AprilTag 识别</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #121417; color: #e8eaed; font-family: "Noto Sans CJK SC", "Source Han Sans SC", sans-serif; }
  header { display: flex; justify-content: space-between; align-items: baseline; padding: 16px 24px 8px; }
  h1 { margin: 0; font-size: 20px; font-weight: 600; }
  #count { color: #8ab4f8; font-size: 16px; }
  #views { display: flex; gap: 16px; padding: 8px 24px 24px; align-items: flex-start; }
  section { flex: 1; min-width: 0; background: #1c1f24; border-radius: 10px; padding: 12px; }
  h2 { margin: 0 0 8px; font-size: 14px; color: #9aa0a6; font-weight: 500; }
  .view { background: #000; border-radius: 8px; overflow: hidden; }
  img { display: block; width: 100%; height: auto; }
  .empty { color: #9aa0a6; font-size: 14px; margin-top: 8px; }
  .tag { padding: 8px 0; border-top: 1px solid #2d3136; font-size: 14px; line-height: 1.5; }
  .tag b { color: #81c995; }
  @media (max-width: 800px) {
    #views { flex-direction: column; }
  }
</style>
</head>
<body>
<header>
  <h1>USB Orbbec · tag36h11</h1>
  <div id="count">等待识别</div>
</header>
<div id="views"></div>
<script>
function fmt(v) { return Number(v).toFixed(3); }
let built = false;
function ensure(data) {
  if (built) return;
  document.getElementById('views').innerHTML = data.cameras.map(function (cam, i) {
    return '<section><h2>' + cam.device + ' 相机坐标系 X右 Y下</h2><div class="view"><img id="plot' + i +
      '" src="/plot/' + i + '" alt="' + cam.device + '"></div><div id="list' + i + '" class="empty">等待识别</div></section>';
  }).join('');
  built = true;
}
async function poll() {
  try {
    const data = await (await fetch('/status', {cache: 'no-store'})).json();
    ensure(data);
    const total = data.cameras.reduce(function (sum, cam) { return sum + cam.count; }, 0);
    document.getElementById('count').textContent = total
      ? ('两路共识别到 ' + total + ' 个标签')
      : '未识别到标签';
    data.cameras.forEach(function (cam, i) {
      const plot = document.getElementById('plot' + i);
      if (plot) plot.src = '/plot/' + i + '?t=' + Date.now();
      const list = document.getElementById('list' + i);
      if (!list) return;
      if (!cam.tags.length) {
        list.className = 'empty';
        list.textContent = cam.online ? '画面中没有 tag36h11' : '相机未打开';
        return;
      }
      list.className = '';
      list.innerHTML = cam.tags.map(function (tag) {
        const pose = tag.t
          ? ('位置 ' + tag.t.map(fmt).join(', ') + ' m<br>姿态 ' + tag.rpy_deg.map(function (v) { return Number(v).toFixed(1); }).join(', ') + ' °')
          : '位姿计算中';
        return '<div class="tag"><b>id ' + tag.id + '</b> · 像素 (' +
          Math.round(tag.center[0]) + ', ' + Math.round(tag.center[1]) + ')<br>' + pose + '</div>';
      }).join('');
    });
  } catch (err) {
    document.getElementById('count').textContent = '连接中断';
  }
}
setInterval(poll, 300);
poll();
</script>
</body>
</html>
"""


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


class CameraSlot:
    def __init__(self, device, family):
        self.device = device
        self.online = False
        self.lock = threading.Lock()
        self.jpeg = None
        self.tags = []
        self.camera_params = None
        self.camera_matrix = None
        self.distortion = None
        self.last_log = 0.0
        self.detector = Detector(
            families=family,
            nthreads=2,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0,
        )


class MjpegGrabber:
    """保持设备打开，只在取一帧时开流。两台全速 USB 相机不能同时开流。"""

    _S_FMT = 3234878981
    _S_PARM = 3234616854
    _REQBUFS = 3222558216
    _QUERYBUF = 3227014665
    _QBUF = 3227014671
    _DQBUF = 3227014673
    _STREAMON = 1074026002
    _STREAMOFF = 1074026003
    _MJPG = 0x47504A4D

    def __init__(self, path):
        self.path = path
        self.fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        self.maps = []
        self.streaming = False
        fmt = bytearray(208)
        struct.pack_into('I', fmt, 0, 1)
        struct.pack_into('IIII', fmt, 8, 320, 240, self._MJPG, 1)
        self._ioctl(self._S_FMT, fmt)
        parm = bytearray(204)
        struct.pack_into('I', parm, 0, 1)
        struct.pack_into('II', parm, 12, 1, 30)
        self._ioctl(self._S_PARM, parm)
        req = bytearray(20)
        struct.pack_into('III', req, 0, 3, 1, 1)
        self._ioctl(self._REQBUFS, req)
        for index in range(3):
            buf = self._buffer(index)
            self._ioctl(self._QUERYBUF, buf)
            length = struct.unpack_from('I', buf, 72)[0]
            offset = struct.unpack_from('I', buf, 64)[0]
            self.maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=offset))

    def _ioctl(self, request, buf):
        return fcntl.ioctl(self.fd, request, buf, True)

    def _buffer(self, index):
        buf = bytearray(88)
        struct.pack_into('II', buf, 0, index, 1)
        struct.pack_into('I', buf, 60, 1)
        return buf

    def _queue_all(self):
        for index in range(len(self.maps)):
            try:
                self._ioctl(self._QBUF, self._buffer(index))
            except OSError:
                pass

    def _stream_on(self):
        if self.streaming:
            return
        self._queue_all()
        self._ioctl(self._STREAMON, struct.pack('I', 1))
        self.streaming = True

    def _stream_off(self):
        if not self.streaming:
            return
        try:
            self._ioctl(self._STREAMOFF, struct.pack('I', 1))
        finally:
            self.streaming = False

    def read(self):
        self._stream_on()
        try:
            ready, _, _ = select.select([self.fd], [], [], 0.6)
            if not ready:
                return None
            buf = self._buffer(0)
            self._ioctl(self._DQBUF, buf)
            index = struct.unpack_from('I', buf, 0)[0]
            used = struct.unpack_from('I', buf, 8)[0]
            payload = bytes(self.maps[index][:used])
            self._ioctl(self._QBUF, buf)
        finally:
            self._stream_off()
        return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)

    def close(self):
        self._stream_off()
        for item in self.maps:
            item.close()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class AprilTagDetectNode(Node):
    def __init__(self):
        super().__init__('apriltag_detect')
        self.declare_parameter('video_devices', '/dev/video0,/dev/video2')
        self.declare_parameter('tag_family', 'tag36h11')
        self.declare_parameter('tag_size', 0.025)
        self.declare_parameter('camera_fx', 0.0)
        self.declare_parameter('camera_fy', 0.0)
        self.declare_parameter('show_window', False)
        self.declare_parameter('web_port', 8090)

        device_text = self.get_parameter('video_devices').value
        self.tag_family = self.get_parameter('tag_family').value
        self.tag_size = float(self.get_parameter('tag_size').value)
        self.camera_fx = float(self.get_parameter('camera_fx').value)
        self.camera_fy = float(self.get_parameter('camera_fy').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        self.web_port = int(self.get_parameter('web_port').value)
        self.cameras = [CameraSlot(item.strip(), self.tag_family) for item in device_text.split(',') if item.strip()]

        self.bridge = CvBridge()
        self.running = True
        self.publish_lock = threading.Lock()
        self.result_pub = self.create_publisher(Image, '~/image_result', 1)
        self.detection_pubs = [
            self.create_publisher(AprilTagDetectionArray, '~/detections_%d' % index, 1)
            for index in range(len(self.cameras))
        ]

        self.web_server = ThreadingHTTPServer(('0.0.0.0', self.web_port), self._make_handler())
        self.web_server.daemon_threads = True
        threading.Thread(target=self.web_server.serve_forever, daemon=True).start()
        threading.Thread(target=self.capture_loop, daemon=True).start()
        self.get_logger().info(
            'USB AprilTag 识别已启动: devices=%s family=%s size=%.4fm'
            % (','.join(cam.device for cam in self.cameras), self.tag_family, self.tag_size)
        )
        self.get_logger().info('两台相机是 USB 全速，不能同时拉流。设备保持打开，轮流开流')
        self.get_logger().info('可视化页面: http://0.0.0.0:%d' % self.web_port)

    def _set_intrinsics(self, cam, image):
        height, width = image.shape[:2]
        fx = self.camera_fx if self.camera_fx > 0 else float(width)
        fy = self.camera_fy if self.camera_fy > 0 else float(height)
        cx = width / 2.0
        cy = height / 2.0
        cam.camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam.distortion = np.zeros(5, dtype=np.float64)
        cam.camera_params = (fx, fy, cx, cy)
        self.get_logger().info('%s %dx%d，近似内参 fx=%.1f fy=%.1f' % (cam.device, width, height, fx, fy))

    def capture_loop(self):
        grabbers = []
        counts = [0] * len(self.cameras)
        window_start = time.time()
        try:
            for cam in self.cameras:
                grabbers.append(MjpegGrabber(cam.device))
                self.get_logger().info('已打开 USB 相机 %s' % cam.device)
            while self.running and rclpy.ok():
                for index, cam in enumerate(self.cameras):
                    if not self.running:
                        break
                    try:
                        frame = grabbers[index].read()
                    except Exception as exc:
                        self.get_logger().error('%s 取帧失败: %s' % (cam.device, exc))
                        frame = None
                    if frame is None:
                        continue
                    cam.online = True
                    if cam.camera_params is None:
                        self._set_intrinsics(cam, frame)
                    header = Header()
                    header.stamp = self.get_clock().now().to_msg()
                    header.frame_id = 'usb_cam_%d' % index
                    self.process(index, cam, frame, header)
                    counts[index] += 1
                now = time.time()
                if now - window_start >= 2.0:
                    elapsed = now - window_start
                    text = '  '.join(
                        '%s %.1fHz' % (cam.device, counts[i] / elapsed)
                        for i, cam in enumerate(self.cameras)
                    )
                    self.get_logger().info(text)
                    counts = [0] * len(self.cameras)
                    window_start = now
        finally:
            for grabber in grabbers:
                grabber.close()

    def _store_placeholder(self, cam, text):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(image, text, (8, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        ok, encoded = cv2.imencode('.jpg', image)
        if ok:
            with cam.lock:
                cam.jpeg = encoded.tobytes()
                cam.tags = []

    def _make_handler(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                path = self.path.split('?', 1)[0]
                if path == '/':
                    body = PAGE.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/status':
                    cameras = []
                    for cam in node.cameras:
                        with cam.lock:
                            tags = list(cam.tags)
                            online = cam.online
                        cameras.append({
                            'device': cam.device,
                            'online': online,
                            'count': len(tags),
                            'tags': tags,
                        })
                    body = json.dumps({'family': node.tag_family, 'cameras': cameras}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path.startswith('/plot/'):
                    try:
                        index = int(path.rsplit('/', 1)[-1])
                        cam = node.cameras[index]
                    except (ValueError, IndexError):
                        self.send_error(404)
                        return
                    with cam.lock:
                        jpeg = cam.jpeg
                    if jpeg is None:
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                else:
                    self.send_error(404)

        return Handler

    def process(self, index, cam, bgr, header):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        estimate_pose = cam.camera_params is not None
        tags = cam.detector.detect(
            gray,
            estimate_tag_pose=estimate_pose,
            camera_params=cam.camera_params,
            tag_size=self.tag_size if estimate_pose else None,
        )
        tags = sorted(tags, key=lambda tag: tag.tag_id)

        array = AprilTagDetectionArray()
        array.header = header
        lines = []
        summaries = []
        for tag in tags:
            detection = AprilTagDetection()
            detection.id = int(tag.tag_id)
            detection.size = float(self.tag_size)
            if tag.pose_t is not None and tag.pose_R is not None:
                t = np.asarray(tag.pose_t, dtype=np.float64).reshape(3)
                qx, qy, qz, qw = rotation_to_quaternion(tag.pose_R)
                roll, pitch, yaw = rotation_to_rpy(tag.pose_R)
                detection.pose.header = header
                detection.pose.pose.pose.position.x = float(t[0])
                detection.pose.pose.pose.position.y = float(t[1])
                detection.pose.pose.pose.position.z = float(t[2])
                detection.pose.pose.pose.orientation.x = qx
                detection.pose.pose.pose.orientation.y = qy
                detection.pose.pose.pose.orientation.z = qz
                detection.pose.pose.pose.orientation.w = qw
                cx, cy = tag.center
                rpy_deg = [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
                lines.append(
                    'id=%d center=(%.0f,%.0f) t=(%.3f, %.3f, %.3f)m rpy=(%.1f, %.1f, %.1f)deg'
                    % (tag.tag_id, cx, cy, t[0], t[1], t[2], rpy_deg[0], rpy_deg[1], rpy_deg[2])
                )
                summaries.append({
                    'id': int(tag.tag_id),
                    'center': [float(cx), float(cy)],
                    't': [float(t[0]), float(t[1]), float(t[2])],
                    'rpy_deg': rpy_deg,
                })
            else:
                cx, cy = tag.center
                lines.append('id=%d center=(%.0f,%.0f) 等待相机内参' % (tag.tag_id, cx, cy))
                summaries.append({'id': int(tag.tag_id), 'center': [float(cx), float(cy)]})
            array.detections.append(detection)

        plot = self.render_plot(cam, tags)
        ok, encoded = cv2.imencode('.jpg', plot, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            jpeg = encoded.tobytes()
            with cam.lock:
                cam.jpeg = jpeg
                cam.tags = summaries
            self._save_plot(cam, jpeg)

        with self.publish_lock:
            self.detection_pubs[index].publish(array)
            self.result_pub.publish(self.bridge.cv2_to_imgmsg(plot, encoding='bgr8'))

        now = time.time()
        if lines and now - cam.last_log > 1.0:
            cam.last_log = now
            self.get_logger().info('%s 识别到 %d 个: %s' % (cam.device, len(lines), ' | '.join(lines)))

        if self.show_window:
            cv2.imshow(cam.device, plot)
            cv2.waitKey(1)

    def _save_plot(self, cam, jpeg):
        folder = '/home/ubuntu/error_control/plots'
        os.makedirs(folder, exist_ok=True)
        name = cam.device.strip('/').replace('/', '_') + '.jpg'
        with open(os.path.join(folder, name), 'wb') as handle:
            handle.write(jpeg)

    def render_plot(self, cam, tags):
        """相机坐标系的 X-Y 平面。原点是光心，X 向右，Y 向下，单位米。"""
        width, height = 640, 480
        image = np.full((height, width, 3), (38, 34, 32), np.uint8)
        margin = 52
        drawn = []
        samples = [(0.0, 0.0)]
        for tag in tags:
            if tag.pose_t is None or tag.pose_R is None:
                continue
            translation = np.asarray(tag.pose_t, np.float64).reshape(3)
            rotation = np.asarray(tag.pose_R, np.float64).reshape(3, 3)
            drawn.append((tag, translation, rotation))
            samples.append((float(translation[0]), float(translation[1])))
        xs = [item[0] for item in samples]
        ys = [item[1] for item in samples]
        half = max(max(abs(min(xs)), abs(max(xs))), max(abs(min(ys)), abs(max(ys))), 0.15) * 1.4
        scale = min(width - 2 * margin, height - 2 * margin) / (2.0 * half)
        origin = (width // 2, height // 2)

        def to_px(x_m, y_m):
            return int(origin[0] + x_m * scale), int(origin[1] + y_m * scale)

        step = 0.1 if half < 0.8 else 0.2
        count = int(half / step) + 1
        for index in range(-count, count + 1):
            value = index * step
            cv2.line(image, to_px(value, -half), to_px(value, half), (64, 58, 55), 1)
            cv2.line(image, to_px(-half, value), to_px(half, value), (64, 58, 55), 1)
        cv2.arrowedLine(image, to_px(-half * 0.92, 0), to_px(half * 0.92, 0), (60, 60, 220), 2, tipLength=0.04)
        cv2.arrowedLine(image, to_px(0, -half * 0.92), to_px(0, half * 0.92), (80, 180, 80), 2, tipLength=0.04)
        cv2.putText(image, 'X', (width - 36, origin[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 230), 2, cv2.LINE_AA)
        cv2.putText(image, 'Y', (origin[0] + 10, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 200, 80), 2, cv2.LINE_AA)
        title = '%s   tags %d' % (cam.device, len(drawn))
        cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.circle(image, origin, 4, (200, 200, 200), -1)

        half_size = self.tag_size / 2.0
        local = np.array([[-half_size, -half_size, 0.0], [half_size, -half_size, 0.0],
                          [half_size, half_size, 0.0], [-half_size, half_size, 0.0]], np.float64)
        for tag, translation, rotation in drawn:
            corners = (rotation @ local.T).T + translation
            polygon = np.array([to_px(point[0], point[1]) for point in corners], np.int32)
            cv2.polylines(image, [polygon], True, (0, 220, 255), 2, cv2.LINE_AA)
            center = to_px(translation[0], translation[1])
            cv2.circle(image, center, 5, (0, 0, 255), -1)
            x_tip = to_px(translation[0] + rotation[0, 0] * half_size * 1.8,
                          translation[1] + rotation[1, 0] * half_size * 1.8)
            y_tip = to_px(translation[0] + rotation[0, 1] * half_size * 1.8,
                          translation[1] + rotation[1, 1] * half_size * 1.8)
            cv2.arrowedLine(image, center, x_tip, (40, 40, 255), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(image, center, y_tip, (40, 220, 40), 2, cv2.LINE_AA, tipLength=0.35)
            yaw = math.degrees(rotation_to_rpy(rotation)[2])
            text = 'id%d z=%.2f yaw=%.0f' % (tag.tag_id, translation[2], yaw)
            cv2.putText(image, text, (center[0] + 8, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        if not drawn:
            cv2.putText(image, 'no tag', (origin[0] - 36, origin[1] - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
        return image


def main():
    rclpy.init()
    node = AprilTagDetectNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.running = False
        node.web_server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
