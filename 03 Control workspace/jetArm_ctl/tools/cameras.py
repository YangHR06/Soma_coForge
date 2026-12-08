#!/usr/bin/env python3
# coding: utf-8
"""按「设备名」而不是「索引」定位相机。

为什么必须这样：Windows 上 cv2.VideoCapture(index) 的索引是后端相关的，而且会随着
插拔、虚拟摄像头安装而整体平移。实测这台机器上：

    MSMF  的 0,1   和   DSHOW 的 0,1   不是同一对物理相机
    DSHOW 顺序：  [0] Astra Pro HD Camera
                  [1] EV Camera Pro      <- 虚拟摄像头
                  [2] HP True Vision FHD Camera
                  [3] Astra Pro HD Camera

旧代码 `cv2.VideoCapture(i, CAP_MSMF)` 失败才退到 `CAP_DSHOW`，意味着同一个 i
在两台机器/两次插拔后可能指向不同相机，而画面"看起来正常"，很难发现。

本模块的做法：
    1. 只用 DirectShow（pygrabber 拿到的名字顺序就是 DSHOW 的索引顺序）；
    2. 名字 -> 索引 的映射写在 tools/cameras.json，重复名用 occurrence 区分；
    3. 每次打开前校验名字，对不上就报错，绝不静默用错相机。

命令行：
    python tools/cameras.py --list          列出所有相机
    python tools/cameras.py --write         把当前枚举结果写进 cameras.json
"""
import json
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "tools", "cameras.json")


def _install_tolerant_name_reader():
    """让 pygrabber 的枚举容忍读取失败的设备。

    pygrabber 在 get_available_filters() 里对每个 moniker 调 get_moniker_name()，
    任何一个设备读 FriendlyName 抛 COMError（典型原因：设备已拔掉但 moniker 还在，
    或者虚拟摄像头注册表残缺），整个枚举就崩了，索引也就无从谈起。

    这里替换成"失败就退到显示名，再失败就给占位符"，保证**枚举顺序不丢项** ——
    顺序才是索引的来源，名字读不出来可以忍，跳过一个设备就绝不能忍。
    """
    try:
        from pygrabber import dshow_graph
    except ImportError:
        return False
    original = dshow_graph.get_moniker_name

    def tolerant(moniker):
        try:
            return original(moniker)
        except Exception:
            try:
                return "unknown: %s" % moniker.GetDisplayName(None, None)
            except Exception:
                return "unknown device"

    dshow_graph.get_moniker_name = tolerant
    return True


def list_dshow_cameras():
    """返回 [(index, name)]，顺序即 CAP_DSHOW 的索引顺序。读不出名字的设备不会丢。"""
    if not _install_tolerant_name_reader():
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(enumerate(FilterGraph().get_input_devices()))
    except Exception as exc:
        print("警告: 枚举 DirectShow 设备失败（%s: %s）" % (type(exc).__name__, exc), flush=True)
        return []


def load_config(path=CONFIG):
    if not os.path.exists(path):
        return {"roles": {}}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_config(data, path=CONFIG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def build_roles(preferred_names=("astra",)):
    """从当前枚举结果推断角色：按名字里是否含优先词挑出真实相机，按出现顺序编号。"""
    devices = list_dshow_cameras()
    roles = {}
    counters = {}
    for index, name in devices:
        lowered = name.lower()
        if not any(word in lowered for word in preferred_names):
            continue
        occurrence = counters.get(name, 0)
        counters[name] = occurrence + 1
        roles["cam%d" % index] = {"name": name, "occurrence": occurrence, "index_hint": index}
    return {"devices": [{"index": i, "name": n} for i, n in devices], "roles": roles}


def resolve(role, path=CONFIG, verbose=True):
    """把角色名解析成当前 DSHOW 索引。解析不到就抛异常，不猜。"""
    config = load_config(path)
    roles = config.get("roles", {})
    if role not in roles:
        known = ", ".join(sorted(roles)) or "（空）"
        raise KeyError("cameras.json 里没有角色 %r。已知: %s\n"
                       "先运行: python tools/cameras.py --write" % (role, known))
    entry = roles[role]
    name = entry["name"]
    occurrence = int(entry.get("occurrence", 0))

    devices = list_dshow_cameras()
    if not devices:
        hint = entry.get("index_hint")
        if hint is None:
            raise KeyError("枚举不到任何 DirectShow 设备，cameras.json 里也没有 index_hint")
        print("警告: 枚举不到设备名，退回 cameras.json 里的 index_hint=%d（角色 %s）。"
              "请运行 python tools/cameras.py --list 确认没有认错相机" % (hint, role), flush=True)
        return int(hint)

    matches = [index for index, device_name in devices if device_name == name]
    if not matches:
        raise KeyError("找不到名为 %r 的相机。当前设备: %s"
                       % (name, [n for _, n in devices]))
    if occurrence >= len(matches):
        raise KeyError("名为 %r 的相机只找到 %d 个，配置要求第 %d 个"
                       % (name, len(matches), occurrence))
    index = matches[occurrence]
    if verbose and index != int(entry.get("index_hint", index)):
        print("提示: 角色 %s 的索引从 %s 变成 %d（设备顺序变了，已按名字重新定位）"
              % (role, entry.get("index_hint"), index), flush=True)
    return index


def open_camera(index, width=1280, height=720, fourcc="MJPG", fps=None, warmup=3):
    """只用 DSHOW 打开，返回 (cap, frame)。

    属性设置顺序在这台相机上很敏感，实测（Astra Pro HD, 1280x720）：

        先 FOURCC 再分辨率  -> 1280x720 YUY2  10 fps   （MJPG 请求被忽略）
        先分辨率 再 FOURCC  -> 1280x720 MJPG  15 fps   ✅
        再设置 FPS          -> 退回 YUY2      10 fps   ❌

    所以顺序固定为「分辨率 -> FOURCC」，**之后不要再碰 FPS**。
    MSMF 后端的 720p 能给到 30 fps，但 MSMF 的索引顺序和 DirectShow 不同，
    而能按名字定位设备（pygrabber）只有 DirectShow 这一路。这里优先保证"相机不会认错"，
    15 fps 对慢速修正回路够用；真要 30 fps 见 measure_repeatability.py 的说明。
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)
    for _ in range(warmup):
        cap.read()
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None, None
    return cap, frame


def open_role(role, width=1280, height=720, fourcc="MJPG", fps=None):
    return open_camera(resolve(role), width, height, fourcc, fps)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="相机枚举与角色配置")
    parser.add_argument("--list", action="store_true", help="列出所有 DirectShow 相机")
    parser.add_argument("--write", action="store_true", help="写入 cameras.json")
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()

    devices = list_dshow_cameras()
    print("DirectShow 设备（顺序即 cv2.CAP_DSHOW 的 index）：", flush=True)
    for index, name in devices:
        print("  [%d] %s" % (index, name), flush=True)
    if not devices:
        print("  （没找到设备。缺 pygrabber 就 pip install pygrabber）", flush=True)

    if args.write:
        data = build_roles()
        save_config(data, args.config)
        print("已写入 %s" % args.config, flush=True)
        for role, entry in data["roles"].items():
            print("  %-6s -> %r 第 %d 个（当前索引 %d）"
                  % (role, entry["name"], entry["occurrence"], entry["index_hint"]), flush=True)
        print("如果两个 Astra 分不清哪个是俯视/侧视，运行 tools/identify_cameras.py", flush=True)


if __name__ == "__main__":
    main()
