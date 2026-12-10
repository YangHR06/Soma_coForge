"""六轴机械臂正运动学。

舵机角 q1–q6 的单位是度。触点坐标单位是毫米。
各相邻坐标系的齐次变换与原脚本一致，连乘顺序为 T01 @ T12 @ T23 @ T34 @ T45。
q6 不进入上述变换，只决定坐标系 5 下左右触点的位置。
图表分析见同目录的 arm_analysis.ipynb。
浏览器里的三维模型和同一套调用接口见 viewer/index.html。
"""

from __future__ import annotations

import numpy as np

# 连杆参数 / mm。与变换矩阵里的平移项一致。
D1 = 33.5
A2 = 128.5
A3 = 128.5
A4 = 67.5
FINGER_Z0 = 68.5
FINGER_R = 30.0

# 原脚本没有给出舵机行程。下面是能力分析用的假定限位（度），可在调用处覆盖。
DEFAULT_LIMITS_DEG = np.array(
    [
        [-170.0, 170.0],  # q1 绕基座 z
        [-90.0, 90.0],  # q2 绕 x
        [-130.0, 130.0],  # q3 绕 x
        [-130.0, 130.0],  # q4 绕 x
        [-180.0, 180.0],  # q5 绕末端前一级 z
        [-5.0, 90.0],  # q6 左右触点开合
    ],
    dtype=float,
)

JOINT_NAMES = ("q1", "q2", "q3", "q4", "q5", "q6")


def _as_q(q_deg) -> np.ndarray:
    q = np.asarray(q_deg, dtype=float).reshape(6)
    return q


def transforms(q_deg) -> dict[str, np.ndarray]:
    """返回与原脚本相同的 T01…T45，以及坐标系 5 下的左右触点齐次坐标。

    输入为角度（度）。三角函数使用弧度，否则度制舵机角会把连杆算到错误方向。
    """
    q1, q2, q3, q4, q5, q6 = np.deg2rad(_as_q(q_deg))
    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c3, s3 = np.cos(q3), np.sin(q3)
    c4, s4 = np.cos(q4), np.sin(q4)
    c5, s5 = np.cos(q5), np.sin(q5)
    c6, s6 = np.cos(q6), np.sin(q6)

    T01 = np.array(
        [
            [c1, -s1, 0.0, 0.0],
            [s1, c1, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T12 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c2, -s2, 0.0],
            [0.0, s2, c2, D1],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T23 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c3, -s3, 0.0],
            [0.0, s3, c3, A2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T34 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c4, -s4, 0.0],
            [0.0, s4, c4, A3],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T45 = np.array(
        [
            [c5, -s5, 0.0, 0.0],
            [s5, c5, 0.0, 0.0],
            [0.0, 0.0, 1.0, A4],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    p5L = np.array([0.0, -FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1.0])
    p5R = np.array([0.0, FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1.0])
    return {"T01": T01, "T12": T12, "T23": T23, "T34": T34, "T45": T45, "p5L": p5L, "p5R": p5R}


def forward(q_deg) -> dict[str, np.ndarray]:
    """正运动学。

    返回腕部原点 o5、左右触点 pL / pR、抓取中心 pM（左右触点中点），单位 mm。
    pM 落在关节 5 的轴线上，因此不受 q5 影响。
    """
    pack = transforms(q_deg)
    T = np.eye(4)
    origins = [np.zeros(3)]
    for key in ("T01", "T12", "T23", "T34", "T45"):
        T = T @ pack[key]
        origins.append(T[:3, 3].copy())
    pL = (T @ pack["p5L"])[:3]
    pR = (T @ pack["p5R"])[:3]
    pM = 0.5 * (pL + pR)
    return {
        "T05": T,
        "origins": origins,  # 0, 帧1, 帧2, 帧3, 帧4, 帧5。帧1 原点与基座重合。
        "o5": T[:3, 3].copy(),
        "pL": pL,
        "pR": pR,
        "pM": pM,
        "R5": T[:3, :3].copy(),
    }


def fk_detail(q_deg) -> dict:
    """几何量：各关节轴线、连杆节点、触点。用于雅可比和骨架图。"""
    q1, q2, q3, q4, q5, q6 = np.deg2rad(_as_q(q_deg))

    def rz(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rx(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    R1 = rz(q1)
    o0 = np.zeros(3)
    o2 = R1 @ np.array([0.0, 0.0, D1])
    R2 = R1 @ rx(q2)
    o3 = o2 + R2 @ np.array([0.0, 0.0, A2])
    R3 = R2 @ rx(q3)
    o4 = o3 + R3 @ np.array([0.0, 0.0, A3])
    R4 = R3 @ rx(q4)
    o5 = o4 + R4 @ np.array([0.0, 0.0, A4])
    R5 = R4 @ rz(q5)

    local_z = FINGER_Z0 + FINGER_R * np.sin(q6)
    local_y = FINGER_R * np.cos(q6)
    c = o5 + R5 @ np.array([0.0, 0.0, FINGER_Z0])
    pL = o5 + R5 @ np.array([0.0, -local_y, local_z])
    pR = o5 + R5 @ np.array([0.0, local_y, local_z])
    pM = o5 + R5 @ np.array([0.0, 0.0, local_z])

    # 轴线方向（世界系）和轴上一点。T12 = Trans(z,D1) @ Rx(q2)，所以 q2 的轴过帧 2 原点。
    axes = {
        "q1": (np.array([0.0, 0.0, 1.0]), o0),
        "q2": (R1 @ np.array([1.0, 0.0, 0.0]), o2),
        "q3": (R2 @ np.array([1.0, 0.0, 0.0]), o3),
        "q4": (R3 @ np.array([1.0, 0.0, 0.0]), o4),
        "q5": (R4 @ np.array([0.0, 0.0, 1.0]), o5),
    }
    return {
        "o0": o0,
        "o2": o2,
        "o3": o3,
        "o4": o4,
        "o5": o5,
        "c": c,
        "pL": pL,
        "pR": pR,
        "pM": pM,
        "R5": R5,
        "x5": R5 @ np.array([1.0, 0.0, 0.0]),
        "z5": R5 @ np.array([0.0, 0.0, 1.0]),
        "axes": axes,
        "q6": q6,
        "chain": np.vstack([o0, o2, o3, o4, o5, c]),
    }


def _rot_z(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros(np.shape(a) + (3, 3))
    r[..., 0, 0] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    r[..., 1, 1] = c
    r[..., 2, 2] = 1.0
    return r


def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros(np.shape(a) + (3, 3))
    r[..., 0, 0] = 1.0
    r[..., 1, 1] = c
    r[..., 1, 2] = -s
    r[..., 2, 1] = s
    r[..., 2, 2] = c
    return r


def _chain_batch(q_deg: np.ndarray) -> dict[str, np.ndarray]:
    """批量几何链。各数组第一维是样本。"""
    q = np.deg2rad(np.atleast_2d(np.asarray(q_deg, dtype=float)))
    q1, q2, q3, q4, q5, q6 = (q[:, i] for i in range(6))
    ez = np.array([0.0, 0.0, 1.0])

    def shift(origin: np.ndarray | float, rot: np.ndarray, length: float) -> np.ndarray:
        return origin + np.einsum("nij,j->ni", rot, np.array([0.0, 0.0, length]))

    R1 = _rot_z(q1)
    o2 = shift(0.0, R1, D1)
    R2 = R1 @ _rot_x(q2)
    o3 = shift(o2, R2, A2)
    R3 = R2 @ _rot_x(q3)
    o4 = shift(o3, R3, A3)
    R4 = R3 @ _rot_x(q4)
    o5 = shift(o4, R4, A4)
    R5 = R4 @ _rot_z(q5)

    local_z = FINGER_Z0 + FINGER_R * np.sin(q6)
    local_y = FINGER_R * np.cos(q6)
    zeros = np.zeros_like(q6)

    def place(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        local = np.stack([zeros, y, z], axis=1)
        return o5 + np.einsum("nij,nj->ni", R5, local)

    return {
        "R1": R1,
        "R2": R2,
        "R3": R3,
        "R4": R4,
        "R5": R5,
        "o2": o2,
        "o3": o3,
        "o4": o4,
        "o5": o5,
        "c": place(zeros, np.full_like(q6, FINGER_Z0)),
        "pL": place(-local_y, local_z),
        "pR": place(local_y, local_z),
        "pM": place(zeros, local_z),
        "q6": q6,
        "ez": ez,
    }


def forward_batch(q_deg: np.ndarray) -> dict[str, np.ndarray]:
    """批量正运动学。q_deg 形状 (N, 6)，返回 o5/pL/pR/pM，形状 (N, 3)。"""
    chain = _chain_batch(q_deg)
    return {key: chain[key] for key in ("o5", "pL", "pR", "pM")}


def position_jacobian_batch(q_deg, target: str = "pL") -> np.ndarray:
    """批量位置雅可比，形状 (N, 3, 6)，单位 mm/rad。"""
    if target not in ("pL", "pR", "pM", "o5"):
        raise ValueError(f"未知目标点 {target}")
    chain = _chain_batch(q_deg)
    point = chain[target]
    jac = np.zeros((point.shape[0], 3, 6))
    axis_z = np.tile(chain["ez"], (point.shape[0], 1))
    jac[:, :, 0] = np.cross(axis_z, point)
    jac[:, :, 1] = np.cross(chain["R1"][:, :, 0], point - chain["o2"])
    jac[:, :, 2] = np.cross(chain["R2"][:, :, 0], point - chain["o3"])
    jac[:, :, 3] = np.cross(chain["R3"][:, :, 0], point - chain["o4"])
    jac[:, :, 4] = np.cross(chain["R4"][:, :, 2], point - chain["o5"])
    if target == "pL":
        jac[:, :, 5] = np.cross(-chain["R5"][:, :, 0], point - chain["c"])
    elif target == "pR":
        jac[:, :, 5] = np.cross(chain["R5"][:, :, 0], point - chain["c"])
    elif target == "pM":
        jac[:, :, 5] = chain["R5"][:, :, 2] * (FINGER_R * np.cos(chain["q6"]))[:, None]
    return jac


def position_jacobian(q_deg, target: str = "pL") -> np.ndarray:
    """触点或腕部位置对关节角的雅可比，形状 (3, 6)，单位 mm/rad。

    target 取 "pL"、"pR"、"pM"、"o5"。
    转动关节列是 ω × (p − o)。q6 只让两个触点绕过指心、平行于 x5 的轴相向转动。
    """
    if target not in ("pL", "pR", "pM", "o5"):
        raise ValueError(f"未知目标点 {target}")
    detail = fk_detail(q_deg)
    point = detail[target]
    jac = np.zeros((3, 6))
    for col, name in enumerate(("q1", "q2", "q3", "q4", "q5")):
        axis, origin = detail["axes"][name]
        jac[:, col] = np.cross(axis, point - origin)
    if target == "pL":
        jac[:, 5] = np.cross(-detail["x5"], point - detail["c"])
    elif target == "pR":
        jac[:, 5] = np.cross(detail["x5"], point - detail["c"])
    elif target == "pM":
        jac[:, 5] = detail["z5"] * (FINGER_R * np.cos(detail["q6"]))
    return jac


def jacobian_numeric(q_deg, target: str = "pL", h_deg: float = 1e-4) -> np.ndarray:
    """中心差分雅可比，用来核对解析式。单位同样是 mm/rad。"""
    q = _as_q(q_deg)
    jac = np.zeros((3, 6))
    h_rad = np.deg2rad(h_deg)
    for i in range(6):
        qp = q.copy()
        qm = q.copy()
        qp[i] += h_deg
        qm[i] -= h_deg
        jac[:, i] = (fk_detail(qp)[target] - fk_detail(qm)[target]) / (2.0 * h_rad)
    return jac


def singular_values(jac: np.ndarray) -> np.ndarray:
    """从大到小的奇异值，单位 mm/rad。"""
    return np.linalg.svd(jac, compute_uv=False)


def error_metrics(jac: np.ndarray, sigma_deg: float | np.ndarray) -> dict[str, np.ndarray | float]:
    """独立关节角误差传到末端位置的一阶统计。

    sigma_deg 是每个关节的标准差（度），标量表示六个关节相同。
    位置协方差 Σ = J diag(σ_rad^2) J^T。
    """
    sigma = np.broadcast_to(np.asarray(sigma_deg, dtype=float), (6,)).astype(float)
    sigma_rad = np.deg2rad(sigma)
    weighted = jac * sigma_rad  # 列缩放
    cov = weighted @ weighted.T
    eigval, eigvec = np.linalg.eigh(cov)
    order = np.argsort(eigval)[::-1]
    eigval = np.clip(eigval[order], 0.0, None)
    eigvec = eigvec[:, order]
    sv = singular_values(jac)
    column_mm = np.linalg.norm(jac, axis=0) * np.deg2rad(1.0)  # 每度
    contribution = (np.linalg.norm(jac, axis=0) * sigma_rad) ** 2
    share = contribution / contribution.sum() if contribution.sum() > 0 else contribution
    return {
        "sigma_deg": sigma,
        "cov": cov,
        "std_axes": np.sqrt(eigval),  # 1σ 主轴半径，mm
        "axes": eigvec,
        "rms_mm": float(np.sqrt(np.trace(cov))),
        "singular_values": sv,
        "sigma_min": float(sv[-1]),
        "sigma_max": float(sv[0]),
        "condition": float(sv[0] / sv[-1]) if sv[-1] > 1e-9 else np.inf,
        "manipulability": float(np.prod(sv)),
        "mm_per_deg": column_mm,
        "variance_share": share,
    }


def sample_joints(n: int, limits_deg: np.ndarray | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    limits = DEFAULT_LIMITS_DEG if limits_deg is None else np.asarray(limits_deg, dtype=float)
    rng = np.random.default_rng() if rng is None else rng
    u = rng.random((n, 6))
    return limits[:, 0] + u * (limits[:, 1] - limits[:, 0])


def skeleton(q_deg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回连杆折线、左指、右指，用于绘图。"""
    detail = fk_detail(q_deg)
    left = np.vstack([detail["c"], detail["pL"]])
    right = np.vstack([detail["c"], detail["pR"]])
    return detail["chain"], left, right


def _demo() -> None:
    q0 = np.zeros(6)
    fk = forward(q0)
    print("零位 左触点 xyz / mm:", np.round(fk["pL"], 4))
    print("零位 右触点 xyz / mm:", np.round(fk["pR"], 4))
    print("零位 抓取中心 / mm:", np.round(fk["pM"], 4))
    q = np.array([20.0, -30.0, 45.0, -20.0, 15.0, 25.0])
    for name in ("pL", "pR", "pM", "o5"):
        err = np.max(np.abs(position_jacobian(q, name) - jacobian_numeric(q, name)))
        print(f"雅可比核对 {name}: max|J_ana - J_num| = {err:.3e} mm/rad")
    rng = np.random.default_rng(0)
    batch_q = sample_joints(32, rng=rng)
    for name in ("pL", "pM", "o5"):
        jb = position_jacobian_batch(batch_q, name)
        js = np.stack([position_jacobian(qi, name) for qi in batch_q])
        fb = forward_batch(batch_q)[name]
        fs = np.stack([forward(qi)[name] for qi in batch_q])
        print(
            f"批量核对 {name}: |J|={np.max(np.abs(jb - js)):.3e}, |p|={np.max(np.abs(fb - fs)):.3e}"
        )


if __name__ == "__main__":
    _demo()
