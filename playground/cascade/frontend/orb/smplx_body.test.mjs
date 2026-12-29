import test from "node:test";
import assert from "node:assert/strict";

import { EXPRESSION_FEATURES, POSE_FEATURES, ROOT_TRANSLATION, parseBody, poseBody } from "./smplx_body.js";

function rig() {
  const expressionDirs = new Float32Array(3 * EXPRESSION_FEATURES);
  expressionDirs[1 * EXPRESSION_FEATURES] = 0.01;
  const poseDirs = new Float32Array(27);
  poseDirs[0] = 0.1;
  return {
    template: new Float32Array([0, 0.5, 0, 1, 1, 0, 0, 2.5, 0]),
    faces: new Uint32Array([0, 1, 2]),
    parents: new Int32Array([-1, 0, 1]),
    joints: new Float32Array([0, 0, 0, 0, 1, 0, 0, 2, 0]),
    joint_expression_dirs: new Float32Array(9 * EXPRESSION_FEATURES),
    skin_offsets: new Uint32Array([0, 1, 2, 4]),
    skin_joints: new Uint8Array([0, 1, 1, 2]),
    skin_weights: new Float32Array([1, 1, 0.5, 0.5]),
    pose_offsets: new Uint32Array([0, 1, 1]),
    pose_vertices: new Uint32Array([1]),
    pose_dirs: poseDirs,
    expression_vertices: new Uint32Array([0]),
    expression_dirs: expressionDirs,
  };
}

function frame({ elbowZ = 0, expression = 0, root = [0, 1.3, 0] } = {}) {
  const values = new Float32Array(271);
  values[5] = elbowZ;
  values[POSE_FEATURES] = expression;
  values.set(root, ROOT_TRANSLATION);
  return values;
}

function assertClose(actual, expected, tolerance = 1e-6) {
  assert.equal(actual.length, expected.length);
  expected.forEach((value, index) => assert.ok(Math.abs(actual[index] - value) < tolerance, `${index}: ${actual[index]} != ${value}`));
}

test("the rest pose is the template moved by the root translation", () => {
  assertClose(poseBody(rig(), frame()), [0, 1.8, 0, 1, 2.3, 0, 0, 3.8, 0]);
});

test("a bent elbow swings the arm and hand about it, with the corrective applied before skinning", () => {
  const posed = poseBody(rig(), frame({ elbowZ: Math.PI / 2, root: [0, 0, 0] }));
  assertClose(posed, [0, 0.5, 0, 0, 1.9, 0, -1.5, 1, 0]);
});

test("expression offsets move the rest mesh, and joints follow their expression offsets before posing", () => {
  const body = rig();
  body.joint_expression_dirs[(1 * 3 + 0) * EXPRESSION_FEATURES] = 0.25;
  const posed = poseBody(body, frame({ elbowZ: Math.PI / 2, expression: 2, root: [0, 0, 0] }));
  assertClose(posed, [0, 0.52, 0, 0.5, 1.4, 0, -1, 0.5, 0]);
});

test("the served asset parses into the arrays posing reads, with int16 offsets scaled back per row", () => {
  const body = rig();
  const arrays = {
    template: body.template,
    faces: body.faces,
    parents: body.parents,
    joints: body.joints,
    joint_expression_dirs: body.joint_expression_dirs,
    skin_offsets: body.skin_offsets,
    skin_joints: body.skin_joints,
    skin_weights: body.skin_weights,
    pose_offsets: body.pose_offsets,
    pose_vertices: body.pose_vertices,
    expression_vertices: body.expression_vertices,
    pose_dirs: new Int16Array(body.pose_dirs.map((value) => Math.round((value / 0.1) * 32767))),
    pose_dirs_scale: new Float32Array([0.1 / 32767]),
    expression_dirs: new Int16Array(body.expression_dirs.map((value) => Math.round((value / 0.01) * 32767))),
    expression_dirs_scale: new Float32Array([0.01 / 32767]),
  };
  const header = {};
  let offset = 0;
  for (const [name, array] of Object.entries(arrays)) {
    header[name] = { dtype: array.constructor.name.replace("Array", "").toLowerCase(), shape: [array.length], offset };
    offset += Math.ceil(array.byteLength / 4) * 4;
  }
  const json = JSON.stringify(header);
  const headerBytes = new TextEncoder().encode(json.padEnd(Math.ceil(json.length / 4) * 4));
  const buffer = new ArrayBuffer(4 + headerBytes.length + offset);
  new DataView(buffer).setUint32(0, headerBytes.length, true);
  new Uint8Array(buffer, 4).set(headerBytes);
  for (const [name, array] of Object.entries(arrays)) new Uint8Array(buffer, 4 + headerBytes.length + header[name].offset).set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
  const parsed = parseBody(buffer);
  assert.equal(parsed.skin_joints.constructor, Uint8Array);
  assertClose(parsed.pose_dirs, body.pose_dirs);
  assertClose(parsed.expression_dirs, body.expression_dirs);
  const pose = frame({ elbowZ: 0.7, expression: 1.5 });
  assertClose(poseBody(parsed, pose), poseBody(body, pose));
});
