export const POSE_FEATURES = 165;
export const EXPRESSION_FEATURES = 100;
export const ROOT_TRANSLATION = POSE_FEATURES + EXPRESSION_FEATURES;
const TYPED_ARRAYS = { float32: Float32Array, uint32: Uint32Array, uint8: Uint8Array, int32: Int32Array, int16: Int16Array };
const BODY_RGB = [0.78, 0.75, 0.71];

export function parseBody(buffer) {
  const headerBytes = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerBytes)));
  const arrays = {};
  for (const [name, { dtype, shape, offset }] of Object.entries(header)) {
    arrays[name] = new TYPED_ARRAYS[dtype](buffer, 4 + headerBytes + offset, shape.reduce((size, extent) => size * extent, 1));
  }
  for (const name of ["pose_dirs", "expression_dirs"]) {
    const quantized = arrays[name];
    const scales = arrays[`${name}_scale`];
    const rowLength = quantized.length / scales.length;
    const dirs = new Float32Array(quantized.length);
    for (let index = 0; index < quantized.length; index += 1) dirs[index] = quantized[index] * scales[Math.floor(index / rowLength)];
    arrays[name] = dirs;
  }
  return arrays;
}

export function axisAngleToMatrix(x, y, z) {
  const angle = Math.hypot(x, y, z);
  if (angle < 1e-8) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const [u, v, w] = [x / angle, y / angle, z / angle];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return [
    t * u * u + c, t * u * v - s * w, t * u * w + s * v,
    t * u * v + s * w, t * v * v + c, t * v * w - s * u,
    t * u * w - s * v, t * v * w + s * u, t * w * w + c,
  ];
}

export function multiply(a, b) {
  const out = new Array(9);
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      out[row * 3 + column] = a[row * 3] * b[column] + a[row * 3 + 1] * b[3 + column] + a[row * 3 + 2] * b[6 + column];
    }
  }
  return out;
}

// Note (Junnan Li): This follows smplx's lbs(): joints come from the rest mesh with its expression, and the pose correctives, driven by each rotation minus identity, are added before skinning.
export function poseBody(body, frame, positions = new Float32Array(body.template.length)) {
  const numJoints = body.parents.length;
  const expression = Float64Array.from(frame.subarray(POSE_FEATURES, ROOT_TRANSLATION));
  const posed = Float64Array.from(body.template);
  const { expression_vertices: faceVertices, expression_dirs: expressionDirs, pose_offsets: poseOffsets, pose_vertices: poseVertices, pose_dirs: poseDirs } = body;
  for (let row = 0; row < faceVertices.length; row += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      let offset = 0;
      const base = (row * 3 + axis) * EXPRESSION_FEATURES;
      for (let component = 0; component < EXPRESSION_FEATURES; component += 1) offset += expressionDirs[base + component] * expression[component];
      posed[faceVertices[row] * 3 + axis] += offset;
    }
  }
  const rotations = [];
  for (let joint = 0; joint < numJoints; joint += 1) rotations.push(axisAngleToMatrix(frame[3 * joint], frame[3 * joint + 1], frame[3 * joint + 2]));
  for (let joint = 1; joint < numJoints; joint += 1) {
    const rotation = rotations[joint];
    const [f0, f1, f2, f3, f4, f5, f6, f7, f8] = [rotation[0] - 1, rotation[1], rotation[2], rotation[3], rotation[4] - 1, rotation[5], rotation[6], rotation[7], rotation[8] - 1];
    if (f0 === 0 && f1 === 0 && f2 === 0 && f3 === 0 && f4 === 0 && f5 === 0 && f6 === 0 && f7 === 0 && f8 === 0) continue;
    for (let row = poseOffsets[joint - 1]; row < poseOffsets[joint]; row += 1) {
      const vertex = poseVertices[row] * 3;
      for (let axis = 0, base = row * 27; axis < 3; axis += 1, base += 9) {
        posed[vertex + axis] += poseDirs[base] * f0 + poseDirs[base + 1] * f1 + poseDirs[base + 2] * f2 + poseDirs[base + 3] * f3 + poseDirs[base + 4] * f4
          + poseDirs[base + 5] * f5 + poseDirs[base + 6] * f6 + poseDirs[base + 7] * f7 + poseDirs[base + 8] * f8;
      }
    }
  }
  const joints = [];
  for (let joint = 0; joint < numJoints; joint += 1) {
    joints.push([0, 1, 2].map((axis) => {
      let position = body.joints[joint * 3 + axis];
      const base = (joint * 3 + axis) * EXPRESSION_FEATURES;
      for (let component = 0; component < EXPRESSION_FEATURES; component += 1) position += body.joint_expression_dirs[base + component] * expression[component];
      return position;
    }));
  }
  const transforms = new Float64Array(numJoints * 12);
  const worldRotations = [];
  const worldPositions = [];
  for (let joint = 0; joint < numJoints; joint += 1) {
    const parent = body.parents[joint];
    if (parent < 0) {
      worldRotations.push(rotations[joint]);
      worldPositions.push(joints[joint]);
    } else {
      const rotation = worldRotations[parent];
      const bone = [0, 1, 2].map((axis) => joints[joint][axis] - joints[parent][axis]);
      worldRotations.push(multiply(rotation, rotations[joint]));
      worldPositions.push([0, 1, 2].map((row) => worldPositions[parent][row] + rotation[row * 3] * bone[0] + rotation[row * 3 + 1] * bone[1] + rotation[row * 3 + 2] * bone[2]));
    }
    const rotation = worldRotations[joint];
    for (let row = 0; row < 3; row += 1) {
      transforms[joint * 12 + row * 4] = rotation[row * 3];
      transforms[joint * 12 + row * 4 + 1] = rotation[row * 3 + 1];
      transforms[joint * 12 + row * 4 + 2] = rotation[row * 3 + 2];
      transforms[joint * 12 + row * 4 + 3] = worldPositions[joint][row] - rotation[row * 3] * joints[joint][0] - rotation[row * 3 + 1] * joints[joint][1] - rotation[row * 3 + 2] * joints[joint][2];
    }
  }
  const { skin_offsets: skinOffsets, skin_joints: skinJoints, skin_weights: skinWeights } = body;
  const [tx, ty, tz] = [frame[ROOT_TRANSLATION], frame[ROOT_TRANSLATION + 1], frame[ROOT_TRANSLATION + 2]];
  for (let vertex = 0; vertex < posed.length; vertex += 3) {
    let m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0, m6 = 0, m7 = 0, m8 = 0, m9 = 0, m10 = 0, m11 = 0;
    for (let entry = skinOffsets[vertex / 3]; entry < skinOffsets[vertex / 3 + 1]; entry += 1) {
      const weight = skinWeights[entry];
      const base = skinJoints[entry] * 12;
      m0 += weight * transforms[base]; m1 += weight * transforms[base + 1]; m2 += weight * transforms[base + 2]; m3 += weight * transforms[base + 3];
      m4 += weight * transforms[base + 4]; m5 += weight * transforms[base + 5]; m6 += weight * transforms[base + 6]; m7 += weight * transforms[base + 7];
      m8 += weight * transforms[base + 8]; m9 += weight * transforms[base + 9]; m10 += weight * transforms[base + 10]; m11 += weight * transforms[base + 11];
    }
    const [x, y, z] = [posed[vertex], posed[vertex + 1], posed[vertex + 2]];
    positions[vertex] = m0 * x + m1 * y + m2 * z + m3 + tx;
    positions[vertex + 1] = m4 * x + m5 * y + m6 * z + m7 + ty;
    positions[vertex + 2] = m8 * x + m9 * y + m10 * z + m11 + tz;
  }
  return positions;
}

const VERTEX_SHADER = `#version 300 es
in vec3 position;
in vec3 normal;
uniform mat4 viewProjection;
out vec3 surfaceNormal;
void main() {
  surfaceNormal = normal;
  gl_Position = viewProjection * vec4(position, 1.0);
}`;
const FRAGMENT_SHADER = `#version 300 es
precision mediump float;
in vec3 surfaceNormal;
uniform vec3 color;
out vec4 fragment;
void main() {
  vec3 n = normalize(gl_FrontFacing ? surfaceNormal : -surfaceNormal);
  float key = max(dot(n, normalize(vec3(0.4, 0.7, 0.8))), 0.0);
  float fill = max(dot(n, normalize(vec3(-0.6, 0.2, 0.5))), 0.0);
  fragment = vec4(color * (0.35 + 0.6 * key + 0.2 * fill), 1.0);
}`;

export class MeshRenderer {
  static create(canvas, body) {
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true });
    return gl ? new MeshRenderer(canvas, gl, body) : null;
  }

  constructor(canvas, gl, body) {
    this.canvas = canvas;
    this.gl = gl;
    this.body = body;
    this.positions = new Float32Array(body.template.length);
    this.normals = new Float32Array(body.template.length);
    this.target = null;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX_SHADER], [gl.FRAGMENT_SHADER, FRAGMENT_SHADER]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    this.program = program;
    this.buffers = {};
    for (const name of ["position", "normal"]) {
      this.buffers[name] = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
      gl.bufferData(gl.ARRAY_BUFFER, this.positions.byteLength, gl.DYNAMIC_DRAW);
      const location = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, body.faces, gl.STATIC_DRAW);
    gl.uniform3fv(gl.getUniformLocation(program, "color"), BODY_RGB);
    gl.enable(gl.DEPTH_TEST);
  }

  draw(frame) {
    const { gl, body, positions, normals } = this;
    poseBody(body, frame, positions);
    normals.fill(0);
    const { faces } = body;
    for (let face = 0; face < faces.length; face += 3) {
      const [a, b, c] = [faces[face] * 3, faces[face + 1] * 3, faces[face + 2] * 3];
      const [ux, uy, uz] = [positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]];
      const [vx, vy, vz] = [positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]];
      const normal = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (const vertex of [a, b, c]) {
        normals[vertex] += normal[0];
        normals[vertex + 1] += normal[1];
        normals[vertex + 2] += normal[2];
      }
    }
    for (const [name, data] of [["position", positions], ["normal", normals]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    }
    // Note (Junnan Li): The camera eases after the root translation, so the body stays framed as it walks without the view shaking with each step.
    const root = Array.from(frame.subarray(ROOT_TRANSLATION, ROOT_TRANSLATION + 3));
    this.target = this.target ? this.target.map((value, axis) => value + 0.1 * (root[axis] - value)) : root;
    const pixelRatio = globalThis.devicePixelRatio || 1;
    const width = Math.round((this.canvas.clientWidth || this.canvas.width) * pixelRatio);
    const height = Math.round((this.canvas.clientHeight || this.canvas.height) * pixelRatio);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.program, "viewProjection"), false, viewProjection(this.target, width / height));
    gl.drawElements(gl.TRIANGLES, faces.length, gl.UNSIGNED_INT, 0);
  }
}

// Note (Junnan Li): MIBURI's root translation starts 1.3 m up with the feet near the floor, so this view centred just below it spans mid-thigh to above the head.
export function viewProjection([x, y, z], aspect) {
  const halfHeightM = 0.6;
  const distanceM = 2.4;
  const focal = distanceM / halfHeightM;
  const [scaleX, scaleY] = aspect >= 1 ? [focal / aspect, focal] : [focal, focal * aspect];
  const [near, far] = [0.1, 10];
  const depth = -(far + near) / (far - near);
  const shift = (-2 * far * near) / (far - near);
  const [eyeX, eyeY, eyeZ] = [x, y - 0.05, z + distanceM];
  return new Float32Array([
    scaleX, 0, 0, 0,
    0, scaleY, 0, 0,
    0, 0, depth, -1,
    -scaleX * eyeX, -scaleY * eyeY, depth * -eyeZ + shift, eyeZ,
  ]);
}
