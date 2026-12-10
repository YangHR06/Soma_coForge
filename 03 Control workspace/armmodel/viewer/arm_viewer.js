/* 三维视图。运动学在 arm_kinematics.js。
 * 逆运动学脚本在 arm-ready 之后使用 window.arm：
 *   arm.getJoints()
 *   arm.forward(q)          缺省 q 时用当前关节角
 *   arm.jacobian(q, "pM")   3×6，mm/rad
 *   arm.setJoints(q)        刷新模型和滑条
 *   arm.applyDelta(dqDeg)
 *   arm.setTarget([x, y, z])
 *   arm.getTaskError()      当前任务点到目标的误差
 */
(function () {
  const K = window.ArmKinematics;
  const stage = document.getElementById("stage");
  const panel = document.getElementById("panel");

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdfe6ee);
  const camera = new THREE.PerspectiveCamera(38, 1, 1, 8000);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.prepend(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const sun = new THREE.DirectionalLight(0xffffff, 0.85);
  sun.position.set(280, -460, 720);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xd6e4f0, 0.35);
  fill.position.set(-320, 280, 180);
  scene.add(fill);

  const grid = new THREE.GridHelper(900, 18, 0x9aafc0, 0xc5d0da);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
  scene.add(new THREE.AxesHelper(70));

  const base = new THREE.Mesh(
    new THREE.CylinderGeometry(36, 40, 12, 36),
    new THREE.MeshStandardMaterial({ color: 0x243447, roughness: 0.55, metalness: 0.18 })
  );
  base.rotation.x = Math.PI / 2;
  base.position.z = 6;
  scene.add(base);

  function metal(color) {
    return new THREE.MeshStandardMaterial({ color: color, roughness: 0.38, metalness: 0.16 });
  }

  const linkMat = metal(0x1f4e79);
  const jointMat = metal(0xf4f7fa);
  const leftMat = metal(0xd35400);
  const rightMat = metal(0x1e8449);
  const centerMat = new THREE.MeshStandardMaterial({
    color: 0xf5b041,
    roughness: 0.32,
    metalness: 0.08,
    emissive: 0x8a5a10,
    emissiveIntensity: 0.18,
  });
  const targetMat = new THREE.MeshStandardMaterial({
    color: 0xc0392b,
    roughness: 0.4,
    transparent: true,
    opacity: 0.9,
  });

  const Y_AXIS = new THREE.Vector3(0, 1, 0);
  const linkGeo = new THREE.CylinderGeometry(4.4, 4.4, 1, 18);
  const jointGeo = new THREE.SphereGeometry(7.2, 22, 16);
  const tipGeo = new THREE.SphereGeometry(6.2, 20, 14);

  function makeLink(material) {
    const mesh = new THREE.Mesh(linkGeo, material);
    scene.add(mesh);
    return mesh;
  }

  const armLinks = [0, 1, 2, 3, 4].map(function () {
    return makeLink(linkMat);
  });
  const leftLink = makeLink(leftMat);
  const rightLink = makeLink(rightMat);
  const joints = [0, 1, 2, 3, 4].map(function () {
    const mesh = new THREE.Mesh(jointGeo, jointMat);
    scene.add(mesh);
    return mesh;
  });
  const leftTip = new THREE.Mesh(tipGeo, leftMat);
  const rightTip = new THREE.Mesh(tipGeo, rightMat);
  const centerTip = new THREE.Mesh(new THREE.SphereGeometry(4.2, 16, 12), centerMat);
  scene.add(leftTip, rightTip, centerTip);

  const targetMesh = new THREE.Mesh(new THREE.SphereGeometry(7, 18, 12), targetMat);
  scene.add(targetMesh);
  const errorLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xc0392b })
  );
  scene.add(errorLine);

  const axisLines = [];
  ["#c0392b", "#1f4e79", "#1f4e79", "#1f4e79", "#1a5276"].forEach(function (color) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: color }));
    line.visible = false;
    scene.add(line);
    axisLines.push(line);
  });

  const look = new THREE.Vector3(0, 0, 190);
  let radius = 820;
  let theta = -0.55;
  let phi = 1.12;

  function updateCamera() {
    const sp = Math.sin(phi);
    camera.position.set(
      look.x + radius * sp * Math.cos(theta),
      look.y + radius * sp * Math.sin(theta),
      look.z + radius * Math.cos(phi)
    );
    camera.up.set(0, 0, 1);
    camera.lookAt(look);
  }

  function resize() {
    const w = stage.clientWidth || 1;
    const h = stage.clientHeight || 1;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    draw();
  }

  let queued = 0;
  function draw() {
    if (queued) return;
    queued = requestAnimationFrame(function () {
      queued = 0;
      renderer.render(scene, camera);
    });
  }

  const state = {
    q: [0, 0, 0, 0, 0, 0],
    target: [0, -160, 280],
    task: "pM",
    showAxes: false,
  };
  const listeners = new Set();

  function fmt(v) {
    return (Math.round(v * 10) / 10).toFixed(1);
  }

  function fmtVec(v) {
    return fmt(v[0]) + "  " + fmt(v[1]) + "  " + fmt(v[2]);
  }

  function placeLink(mesh, a, b) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz);
    mesh.visible = len > 0.4;
    if (!mesh.visible) return;
    mesh.scale.set(1, len, 1);
    mesh.position.set(a[0] + dx / 2, a[1] + dy / 2, a[2] + dz / 2);
    mesh.quaternion.setFromUnitVectors(Y_AXIS, new THREE.Vector3(dx / len, dy / len, dz / len));
  }

  function setLine(line, a, b) {
    const pos = line.geometry.attributes.position;
    pos.setXYZ(0, a[0], a[1], a[2]);
    pos.setXYZ(1, b[0], b[1], b[2]);
    pos.needsUpdate = true;
    line.geometry.computeBoundingSphere();
  }

  function placePoint(mesh, p) {
    mesh.position.set(p[0], p[1], p[2]);
  }

  const readouts = {};
  let errorNode = null;
  let statusNode = null;
  const sliderInputs = [];
  const numberInputs = [];
  const targetInputs = [];

  function renderPose(pose) {
    const chain = pose.chain;
    for (let i = 0; i < armLinks.length; i++) placeLink(armLinks[i], chain[i], chain[i + 1]);
    placeLink(leftLink, pose.c, pose.pL);
    placeLink(rightLink, pose.c, pose.pR);
    chain.slice(0, 5).forEach(function (p, i) {
      placePoint(joints[i], p);
    });
    placePoint(leftTip, pose.pL);
    placePoint(rightTip, pose.pR);
    placePoint(centerTip, pose.pM);
    placePoint(targetMesh, state.target);

    const task = pose[state.task];
    setLine(errorLine, task, state.target);
    const model = K.detail(pose.q);
    const specs = ["q1", "q2", "q3", "q4", "q5"];
    specs.forEach(function (name, i) {
      const spec = model.axes[name];
      axisLines[i].visible = state.showAxes;
      if (state.showAxes) setLine(axisLines[i], spec.origin, [
        spec.origin[0] + spec.axis[0] * 28,
        spec.origin[1] + spec.axis[1] * 28,
        spec.origin[2] + spec.axis[2] * 28,
      ]);
    });

    if (readouts.pL) {
      readouts.pL.textContent = fmtVec(pose.pL);
      readouts.pR.textContent = fmtVec(pose.pR);
      readouts.pM.textContent = fmtVec(pose.pM);
      const delta = [
        state.target[0] - task[0],
        state.target[1] - task[1],
        state.target[2] - task[2],
      ];
      const norm = Math.hypot(delta[0], delta[1], delta[2]);
      errorNode.innerHTML = state.task + " 到目标 <b>" + fmt(norm) + "</b> mm";
    }
    draw();
    return pose;
  }

  function publish(pose) {
    listeners.forEach(function (fn) {
      fn(pose, state.q.slice());
    });
  }

  function commit(qDeg, options) {
    const opts = options || {};
    const raw = opts.clamp === false ? Array.from(qDeg, Number) : K.clamp(qDeg);
    state.q = raw.slice();
    raw.forEach(function (value, i) {
      if (sliderInputs[i]) sliderInputs[i].value = String(value);
      if (numberInputs[i]) numberInputs[i].value = fmt(value);
    });
    const pose = K.forward(state.q);
    renderPose(pose);
    publish(pose);
    return pose;
  }

  function buildPanel() {
    panel.innerHTML = "";
    const title = document.createElement("h1");
    title.textContent = "机械臂模型";
    const sub = document.createElement("p");
    sub.className = "sub";
    sub.textContent = "变换与 model.py 一致。逆运动学直接调用页面里的 arm。";
    panel.appendChild(title);
    panel.appendChild(sub);

    const hJoints = document.createElement("h2");
    hJoints.textContent = "关节角 / °";
    panel.appendChild(hJoints);
    K.JOINT_NAMES.forEach(function (name, index) {
      const row = document.createElement("div");
      row.className = "row";
      const label = document.createElement("label");
      label.textContent = name;
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = String(K.LIMITS_DEG[index][0]);
      slider.max = String(K.LIMITS_DEG[index][1]);
      slider.step = "0.1";
      slider.value = "0";
      slider.title = K.LIMITS_DEG[index][0] + "° .. " + K.LIMITS_DEG[index][1] + "°";
      const number = document.createElement("input");
      number.type = "number";
      number.step = "0.1";
      number.value = "0.0";
      slider.addEventListener("input", function () {
        const q = state.q.slice();
        q[index] = Number(slider.value);
        commit(q);
      });
      number.addEventListener("change", function () {
        const q = state.q.slice();
        q[index] = Number(number.value);
        commit(q);
      });
      sliderInputs[index] = slider;
      numberInputs[index] = number;
      row.append(label, slider, number);
      panel.appendChild(row);
    });

    const actions = document.createElement("div");
    actions.className = "actions";
    const zeroBtn = document.createElement("button");
    zeroBtn.type = "button";
    zeroBtn.textContent = "回零位";
    zeroBtn.addEventListener("click", function () {
      commit([0, 0, 0, 0, 0, 0]);
    });
    const demoBtn = document.createElement("button");
    demoBtn.type = "button";
    demoBtn.textContent = "弯折示例";
    demoBtn.addEventListener("click", function () {
      commit([40, 60, -100, 70, 15, 20]);
    });
    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.textContent = "复位视角";
    viewBtn.addEventListener("click", function () {
      look.set(0, 0, 190);
      radius = 820;
      theta = -0.55;
      phi = 1.12;
      updateCamera();
      draw();
    });
    actions.append(zeroBtn, demoBtn, viewBtn);
    panel.appendChild(actions);

    const hPose = document.createElement("h2");
    hPose.textContent = "末端 / mm";
    panel.appendChild(hPose);
    const box = document.createElement("div");
    box.className = "readout";
    [["pL 左触点", "pL"], ["pR 右触点", "pR"], ["pM 中心", "pM"]].forEach(function (item) {
      const span = document.createElement("span");
      span.textContent = item[0];
      const value = document.createElement("div");
      value.textContent = "—";
      readouts[item[1]] = value;
      box.append(span, value);
    });
    panel.appendChild(box);

    const hTarget = document.createElement("h2");
    hTarget.textContent = "目标点 / mm";
    panel.appendChild(hTarget);
    ["x", "y", "z"].forEach(function (axis, index) {
      const row = document.createElement("div");
      row.className = "target";
      const label = document.createElement("label");
      label.textContent = axis;
      const input = document.createElement("input");
      input.type = "number";
      input.step = "1";
      input.value = fmt(state.target[index]);
      input.addEventListener("change", function () {
        const next = state.target.slice();
        next[index] = Number(input.value);
        arm.setTarget(next);
      });
      targetInputs[index] = input;
      row.append(label, input);
      panel.appendChild(row);
    });
    const taskRow = document.createElement("div");
    taskRow.className = "target";
    const taskLabel = document.createElement("label");
    taskLabel.textContent = "点";
    const taskSelect = document.createElement("select");
    K.TASK_POINTS.forEach(function (name) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      if (name === "pM") option.selected = true;
      taskSelect.appendChild(option);
    });
    taskSelect.addEventListener("change", function () {
      state.task = taskSelect.value;
      renderPose(K.forward(state.q));
    });
    taskRow.append(taskLabel, taskSelect);
    panel.appendChild(taskRow);
    errorNode = document.createElement("div");
    errorNode.className = "error";
    panel.appendChild(errorNode);

    const axisRow = document.createElement("label");
    axisRow.style.display = "flex";
    axisRow.style.gap = "8px";
    axisRow.style.marginTop = "10px";
    axisRow.style.fontSize = "12px";
    const axisCheck = document.createElement("input");
    axisCheck.type = "checkbox";
    axisCheck.addEventListener("change", function () {
      state.showAxes = axisCheck.checked;
      renderPose(K.forward(state.q));
    });
    axisRow.append(axisCheck, document.createTextNode("显示关节轴"));
    panel.appendChild(axisRow);

    const hApi = document.createElement("h2");
    hApi.textContent = "逆运动学调用";
    panel.appendChild(hApi);
    const pre = document.createElement("pre");
    pre.textContent = [
      "const q = arm.getJoints()",
      "const s = arm.forward(q)",
      "const J = arm.jacobian(q, arm.getTaskPoint())",
      "const e = arm.getTaskError()",
      "arm.applyDelta(dqDeg)",
      "arm.setTarget([x, y, z])",
    ].join("\n");
    panel.appendChild(pre);

    statusNode = document.createElement("div");
    statusNode.id = "status";
    panel.appendChild(statusNode);
  }

  const canvas = renderer.domElement;
  let drag = null;
  canvas.addEventListener("contextmenu", function (event) {
    event.preventDefault();
  });
  canvas.addEventListener("pointerdown", function (event) {
    canvas.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, button: event.button };
  });
  canvas.addEventListener("pointerup", function () {
    drag = null;
  });
  canvas.addEventListener("pointermove", function (event) {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    const pan = drag.button === 2 || event.shiftKey;
    if (pan) {
      camera.updateMatrixWorld();
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      const scale = radius * 0.0012;
      look.addScaledVector(right, -dx * scale);
      look.addScaledVector(up, dy * scale);
    } else {
      theta -= dx * 0.0075;
      phi = Math.min(Math.PI - 0.08, Math.max(0.12, phi + dy * 0.0075));
    }
    updateCamera();
    draw();
  });
  canvas.addEventListener("wheel", function (event) {
    event.preventDefault();
    radius = Math.min(2400, Math.max(140, radius * Math.exp(event.deltaY * 0.001)));
    updateCamera();
    draw();
  }, { passive: false });

  const arm = {
    limits: K.LIMITS_DEG,
    names: K.JOINT_NAMES,
    rad: K.rad,
    deg: K.deg,
    transforms: K.transforms,
    detail: K.detail,
    jacobian: function (qDeg, target) {
      return K.jacobian(qDeg || state.q, target || state.task);
    },
    forward: function (qDeg) {
      return K.forward(qDeg || state.q);
    },
    getJoints: function () {
      return state.q.slice();
    },
    setJoints: function (qDeg, options) {
      return commit(qDeg, options);
    },
    applyDelta: function (dqDeg, options) {
      const q = state.q.map(function (value, i) {
        return value + Number(dqDeg[i] || 0);
      });
      return commit(q, options);
    },
    getTarget: function () {
      return state.target.slice();
    },
    setTarget: function (xyz) {
      if (!xyz || xyz.length !== 3) throw new Error("目标点必须是 [x, y, z]，单位 mm");
      state.target = Array.from(xyz, Number);
      state.target.forEach(function (value, i) {
        if (targetInputs[i]) targetInputs[i].value = fmt(value);
      });
      const pose = K.forward(state.q);
      renderPose(pose);
      return pose;
    },
    getTaskPoint: function () {
      return state.task;
    },
    setTaskPoint: function (name) {
      if (K.TASK_POINTS.indexOf(name) < 0) throw new Error("未知目标点 " + name);
      state.task = name;
      const select = panel.querySelector("select");
      if (select) select.value = name;
      return renderPose(K.forward(state.q));
    },
    getTaskError: function () {
      const pose = K.forward(state.q);
      const point = pose[state.task];
      const error = [
        state.target[0] - point[0],
        state.target[1] - point[1],
        state.target[2] - point[2],
      ];
      return {
        point: state.task,
        position: point.slice(),
        target: state.target.slice(),
        error: error,
        norm: Math.hypot(error[0], error[1], error[2]),
      };
    },
    onChange: function (fn) {
      listeners.add(fn);
      return function () {
        listeners.delete(fn);
      };
    },
  };

  buildPanel();
  const check = K.selfCheck();
  statusNode.textContent = check.ok
    ? "零位左触点 (0, -30, 426.5)，与 model.py 一致"
    : "运动学自检未通过";
  statusNode.classList.toggle("bad", !check.ok);
  updateCamera();
  resize();
  window.addEventListener("resize", resize);
  commit(state.q);
  window.arm = arm;
  window.dispatchEvent(new CustomEvent("arm-ready", { detail: arm }));
})();
