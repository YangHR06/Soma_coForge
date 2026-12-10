/* 与 model.py 相同的正运动学和位置雅可比。
 * 角度为度，长度为毫米，雅可比单位为 mm/rad。
 * 连杆长度和限位要与 model.py 保持一致。
 *
 * 纯计算：ArmKinematics.forward(q)、ArmKinematics.jacobian(q, "pM")
 * 带三维视图时用 window.arm.setJoints(q)，见 arm_viewer.js。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.ArmKinematics = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const D1 = 33.5;
  const A2 = 128.5;
  const A3 = 128.5;
  const A4 = 67.5;
  const FINGER_Z0 = 68.5;
  const FINGER_R = 30.0;

  const LIMITS_DEG = [
    [-170, 170],
    [-90, 90],
    [-130, 130],
    [-130, 130],
    [-180, 180],
    [-5, 90],
  ];

  const JOINT_NAMES = ["q1", "q2", "q3", "q4", "q5", "q6"];
  const TASK_POINTS = ["pL", "pR", "pM", "o5"];

  function asQ(qDeg) {
    if (!qDeg || qDeg.length !== 6) throw new Error("关节角必须是长度为 6 的数组，单位度");
    return Array.from(qDeg, Number);
  }

  function rad(deg) {
    return (deg * Math.PI) / 180;
  }

  function deg(radians) {
    return (radians * 180) / Math.PI;
  }

  function add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }

  function sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function scale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }

  function cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function mul3(R, v) {
    return [
      R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
      R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
      R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    ];
  }

  function mul33(A, B) {
    const C = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
      }
    }
    return C;
  }

  function rotZ(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [
      [c, -s, 0],
      [s, c, 0],
      [0, 0, 1],
    ];
  }

  function rotX(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [
      [1, 0, 0],
      [0, c, -s],
      [0, s, c],
    ];
  }

  function col(R, index) {
    return [R[0][index], R[1][index], R[2][index]];
  }

  function ident4() {
    return [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
  }

  function mul4(A, B) {
    const C = [0, 1, 2, 3].map(function () {
      return [0, 0, 0, 0];
    });
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        C[i][j] =
          A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] + A[i][3] * B[3][j];
      }
    }
    return C;
  }

  function mul4Point(T, p) {
    return [
      T[0][0] * p[0] + T[0][1] * p[1] + T[0][2] * p[2] + T[0][3] * p[3],
      T[1][0] * p[0] + T[1][1] * p[1] + T[1][2] * p[2] + T[1][3] * p[3],
      T[2][0] * p[0] + T[2][1] * p[1] + T[2][2] * p[2] + T[2][3] * p[3],
    ];
  }

  function transforms(qDeg) {
    const q = asQ(qDeg);
    const q1 = rad(q[0]);
    const q2 = rad(q[1]);
    const q3 = rad(q[2]);
    const q4 = rad(q[3]);
    const q5 = rad(q[4]);
    const q6 = rad(q[5]);
    const c1 = Math.cos(q1);
    const s1 = Math.sin(q1);
    const c2 = Math.cos(q2);
    const s2 = Math.sin(q2);
    const c3 = Math.cos(q3);
    const s3 = Math.sin(q3);
    const c4 = Math.cos(q4);
    const s4 = Math.sin(q4);
    const c5 = Math.cos(q5);
    const s5 = Math.sin(q5);
    const c6 = Math.cos(q6);
    const s6 = Math.sin(q6);
    return {
      T01: [
        [c1, -s1, 0, 0],
        [s1, c1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      T12: [
        [1, 0, 0, 0],
        [0, c2, -s2, 0],
        [0, s2, c2, D1],
        [0, 0, 0, 1],
      ],
      T23: [
        [1, 0, 0, 0],
        [0, c3, -s3, 0],
        [0, s3, c3, A2],
        [0, 0, 0, 1],
      ],
      T34: [
        [1, 0, 0, 0],
        [0, c4, -s4, 0],
        [0, s4, c4, A3],
        [0, 0, 0, 1],
      ],
      T45: [
        [c5, -s5, 0, 0],
        [s5, c5, 0, 0],
        [0, 0, 1, A4],
        [0, 0, 0, 1],
      ],
      p5L: [0, -FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1],
      p5R: [0, FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1],
    };
  }

  function detail(qDeg) {
    const q = asQ(qDeg);
    const q1 = rad(q[0]);
    const q2 = rad(q[1]);
    const q3 = rad(q[2]);
    const q4 = rad(q[3]);
    const q5 = rad(q[4]);
    const q6 = rad(q[5]);
    const R1 = rotZ(q1);
    const o0 = [0, 0, 0];
    const o2 = mul3(R1, [0, 0, D1]);
    const R2 = mul33(R1, rotX(q2));
    const o3 = add(o2, mul3(R2, [0, 0, A2]));
    const R3 = mul33(R2, rotX(q3));
    const o4 = add(o3, mul3(R3, [0, 0, A3]));
    const R4 = mul33(R3, rotX(q4));
    const o5 = add(o4, mul3(R4, [0, 0, A4]));
    const R5 = mul33(R4, rotZ(q5));
    const localZ = FINGER_Z0 + FINGER_R * Math.sin(q6);
    const localY = FINGER_R * Math.cos(q6);
    const c = add(o5, mul3(R5, [0, 0, FINGER_Z0]));
    const pL = add(o5, mul3(R5, [0, -localY, localZ]));
    const pR = add(o5, mul3(R5, [0, localY, localZ]));
    const pM = add(o5, mul3(R5, [0, 0, localZ]));
    return {
      q: q,
      o0: o0,
      o2: o2,
      o3: o3,
      o4: o4,
      o5: o5,
      c: c,
      pL: pL,
      pR: pR,
      pM: pM,
      R5: R5,
      x5: col(R5, 0),
      z5: col(R5, 2),
      axes: {
        q1: { axis: [0, 0, 1], origin: o0 },
        q2: { axis: col(R1, 0), origin: o2 },
        q3: { axis: col(R2, 0), origin: o3 },
        q4: { axis: col(R3, 0), origin: o4 },
        q5: { axis: col(R4, 2), origin: o5 },
      },
      chain: [o0, o2, o3, o4, o5, c],
    };
  }

  function forward(qDeg) {
    const pack = transforms(qDeg);
    let T = ident4();
    const origins = [[0, 0, 0]];
    ["T01", "T12", "T23", "T34", "T45"].forEach(function (key) {
      T = mul4(T, pack[key]);
      origins.push([T[0][3], T[1][3], T[2][3]]);
    });
    const pL = mul4Point(T, pack.p5L);
    const pR = mul4Point(T, pack.p5R);
    const c = mul4Point(T, [0, 0, FINGER_Z0, 1]);
    const pM = scale(add(pL, pR), 0.5);
    const R5 = [0, 1, 2].map(function (row) {
      return [T[row][0], T[row][1], T[row][2]];
    });
    return {
      q: asQ(qDeg),
      T05: T,
      origins: origins,
      o5: origins[5],
      c: c,
      pL: pL,
      pR: pR,
      pM: pM,
      R5: R5,
      chain: [origins[0], origins[2], origins[3], origins[4], origins[5], c],
    };
  }

  function jacobian(qDeg, target) {
    const name = target || "pL";
    if (TASK_POINTS.indexOf(name) < 0) throw new Error("未知目标点 " + name);
    const model = detail(qDeg);
    const point = model[name];
    const jac = [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
    ];
    ["q1", "q2", "q3", "q4", "q5"].forEach(function (joint, column) {
      const spec = model.axes[joint];
      const vel = cross(spec.axis, sub(point, spec.origin));
      jac[0][column] = vel[0];
      jac[1][column] = vel[1];
      jac[2][column] = vel[2];
    });
    let vel6 = [0, 0, 0];
    if (name === "pL") vel6 = cross(scale(model.x5, -1), sub(point, model.c));
    else if (name === "pR") vel6 = cross(model.x5, sub(point, model.c));
    else if (name === "pM") vel6 = scale(model.z5, FINGER_R * Math.cos(rad(model.q[5])));
    jac[0][5] = vel6[0];
    jac[1][5] = vel6[1];
    jac[2][5] = vel6[2];
    return jac;
  }

  function clamp(qDeg) {
    return asQ(qDeg).map(function (value, index) {
      return Math.min(LIMITS_DEG[index][1], Math.max(LIMITS_DEG[index][0], value));
    });
  }

  function selfCheck() {
    const zero = forward([0, 0, 0, 0, 0, 0]);
    const zeroOk =
      Math.abs(zero.pL[0]) < 1e-6 &&
      Math.abs(zero.pL[1] + 30) < 1e-6 &&
      Math.abs(zero.pL[2] - 426.5) < 1e-6 &&
      Math.abs(zero.pR[1] - 30) < 1e-6 &&
      Math.abs(zero.pM[2] - 426.5) < 1e-6;
    const samples = [
      [20, -30, 45, -20, 15, 25],
      [0, 40, 0, 0, 0, 0],
      [40, 60, -100, 70, 15, 20],
    ];
    let maxGap = 0;
    samples.forEach(function (q) {
      const byMatrix = forward(q);
      const byChain = detail(q);
      ["pL", "pR", "pM", "o5", "c"].forEach(function (key) {
        for (let i = 0; i < 3; i++) maxGap = Math.max(maxGap, Math.abs(byMatrix[key][i] - byChain[key][i]));
      });
    });
    return {
      ok: zeroOk && maxGap < 1e-6,
      zeroLeft: zero.pL,
      matrixGapMm: maxGap,
    };
  }

  return {
    D1: D1,
    A2: A2,
    A3: A3,
    A4: A4,
    FINGER_Z0: FINGER_Z0,
    FINGER_R: FINGER_R,
    LIMITS_DEG: LIMITS_DEG,
    JOINT_NAMES: JOINT_NAMES,
    TASK_POINTS: TASK_POINTS,
    rad: rad,
    deg: deg,
    transforms: transforms,
    detail: detail,
    forward: forward,
    jacobian: jacobian,
    clamp: clamp,
    selfCheck: selfCheck,
  };
});
