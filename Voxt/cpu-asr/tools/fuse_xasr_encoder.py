"""Rewrite a Zipformer ONNX encoder checkpoint into fused ``com.sglang`` ops."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def prune_dead(graph: onnx.GraphProto) -> tuple[int, int]:
    """Remove nodes and initializers unreachable from graph outputs."""
    by_out = {o: n for n in graph.node for o in n.output if o}
    needed_tensors = {o.name for o in graph.output}
    needed_nodes = set()
    stack = list(needed_tensors)

    def scan_subgraph(sg: onnx.GraphProto, outer_needed: set[str]) -> None:
        sub_outputs = {o for n in sg.node for o in n.output if o}
        sub_inputs = set()
        for n in sg.node:
            for inp in n.input:
                if inp:
                    sub_inputs.add(inp)
            for attr in n.attribute:
                if attr.g.ByteSize():
                    scan_subgraph(attr.g, outer_needed)
                for sg2 in attr.graphs:
                    scan_subgraph(sg2, outer_needed)
        outer_needed.update(inp for inp in sub_inputs if inp not in sub_outputs)

    while stack:
        t = stack.pop()
        n = by_out.get(t)
        if n is None or id(n) in needed_nodes:
            continue
        needed_nodes.add(id(n))
        for inp in n.input:
            if inp and inp not in needed_tensors:
                needed_tensors.add(inp)
                stack.append(inp)
        ext = set()
        for attr in n.attribute:
            if attr.g.ByteSize():
                scan_subgraph(attr.g, ext)
            for sg2 in attr.graphs:
                scan_subgraph(sg2, ext)
        for inp in ext:
            if inp and inp not in needed_tensors:
                needed_tensors.add(inp)
                stack.append(inp)

    orig_nodes = len(graph.node)
    orig_inits = len(graph.initializer)
    kept_nodes = [n for n in graph.node if id(n) in needed_nodes]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_inits = [init for init in graph.initializer if init.name in needed_tensors]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    return orig_nodes - len(kept_nodes), orig_inits - len(kept_inits)


def build_const_map(
    graph: onnx.GraphProto,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    consts = {}
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    return inits, consts


def rewrite_conv_core(m: onnx.ModelProto, fast_simd: bool) -> int:
    g = m.graph
    inits, consts = build_const_map(g)
    by_name = {n.name: n for n in g.node}

    def val(k: str):
        return inits.get(k, consts.get(k))

    prefixes = [
        n.name[: -len("/in_proj/Add")]
        for n in g.node
        if n.name.endswith("/conv_module1/in_proj/Add")
        or n.name.endswith("/conv_module2/in_proj/Add")
    ]
    insert_before = {}
    new_inits = []
    fused = 0

    for idx, p in enumerate(prefixes):
        in_proj_out = p + "/in_proj/Add_output_0"
        out_sub2 = by_name[p + "/out_proj/Sub_2"]
        exp_node = by_name.get(p + "/Expand")
        if not by_name.get(p + "/Cast") or not exp_node:
            raise RuntimeError(f"Missing Cast/Expand in {p}")
        mask_name = exp_node.input[0]

        if_node = by_name[p + "/depthwise_conv/If"]
        eb = [a.g for a in if_node.attribute if a.name == "else_branch"][0]
        concats = [sn for sn in eb.node if sn.op_type == "Concat"]
        ls_arr = val(concats[1].input[0])
        rs_arr = val(concats[2].input[1])
        if ls_arr is None or rs_arr is None:
            raise RuntimeError(f"Missing scale arrays in {p}")

        cw_node, ca_node = None, None
        for n in g.node:
            if n.op_type == "Conv" and n.name.startswith(p + "/depthwise_conv/"):
                w = inits[n.input[1]]
                if w.shape[2] in (31, 15):
                    cw_node = n
                elif w.shape[2] in (16, 8):
                    ca_node = n
        if cw_node is None or ca_node is None:
            raise RuntimeError(f"Missing depthwise convs in {p}")

        cw_w = inits[cw_node.input[1]][:, 0, :]
        cw_b = inits[cw_node.input[2]]
        ca_w = inits[ca_node.input[1]][:, 0, :]
        ca_b = inits[ca_node.input[2]]

        shift = float(val(p + "/out_proj/Constant_output_0"))
        slope = float(val(p + "/out_proj/Constant_3_output_0"))
        bias = float(val(p + "/out_proj/Constant_4_output_0"))

        tag = f"sgl_cc_{idx}"
        n_cww = numpy_helper.from_array(
            np.ascontiguousarray(cw_w.T, dtype=np.float32), name=f"{tag}_cww"
        )
        n_cwb = numpy_helper.from_array(
            np.ascontiguousarray(cw_b, dtype=np.float32), name=f"{tag}_cwb"
        )
        n_caw = numpy_helper.from_array(
            np.ascontiguousarray(ca_w.T, dtype=np.float32), name=f"{tag}_caw"
        )
        n_cab = numpy_helper.from_array(
            np.ascontiguousarray(ca_b, dtype=np.float32), name=f"{tag}_cab"
        )
        n_ls = numpy_helper.from_array(
            np.ascontiguousarray(ls_arr.T, dtype=np.float32), name=f"{tag}_ls"
        )
        n_rs = numpy_helper.from_array(
            np.ascontiguousarray(rs_arr.T, dtype=np.float32), name=f"{tag}_rs"
        )
        new_inits.extend([n_cww, n_cwb, n_caw, n_cab, n_ls, n_rs])

        _ = fast_simd
        custom = helper.make_node(
            "ZipformerConvCore",
            inputs=[
                in_proj_out,
                mask_name,
                n_cww.name,
                n_cwb.name,
                n_caw.name,
                n_cab.name,
                n_ls.name,
                n_rs.name,
            ],
            outputs=[out_sub2.output[0]],
            name=p + "/ZipformerConvCore",
            domain="com.sglang",
            k_chunk=int(cw_w.shape[1]),
            k_causal=int(ca_w.shape[1]),
            shift=shift,
            slope=slope,
            bias=bias,
        )
        insert_before[id(out_sub2)] = custom
        fused += 1

    new_nodes = [insert_before.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    return fused


def rewrite_relpos_softmax(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    by_out = {o: n for n in g.node for o in n.output if o}
    prefixes = [
        n.name[: -len("/Softmax")]
        for n in g.node
        if n.name.endswith("/self_attn_weights/Softmax")
    ]
    replace_map = {}
    fused = 0
    for p in prefixes:
        sm = by_name[p + "/Softmax"]
        wh = by_name.get(p + "/Where")
        if (p + "/MatMul") not in by_name or (p + "/MatMul_1") not in by_name or not wh:
            raise RuntimeError(f"Missing expected nodes in {p}")
        cast3 = by_out.get(wh.input[0])
        if not cast3 or cast3.op_type != "Cast":
            raise RuntimeError(f"Unexpected mask Cast in {p}")
        replace_map[id(sm)] = helper.make_node(
            "RelPosAttnSoftmax",
            inputs=[p + "/MatMul_output_0", p + "/MatMul_1_output_0", cast3.input[0]],
            outputs=[sm.output[0]],
            name=p + "/RelPosAttnSoftmax",
            domain="com.sglang",
        )
        fused += 1

    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return fused


def rewrite_self_attn_apply(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    prefixes = [
        n.name[: -len("/Reshape_1")]
        for n in g.node
        if n.name.endswith("/self_attn1/Reshape_1")
        or n.name.endswith("/self_attn2/Reshape_1")
    ]
    replace_map = {}
    for p in prefixes:
        r1 = by_name[p + "/Reshape_1"]
        layer_pfx = p.rsplit("/", 1)[0]
        replace_map[id(r1)] = helper.make_node(
            "SelfAttnApply",
            inputs=[
                layer_pfx + "/self_attn_weights/Softmax_output_0",
                p + "/in_proj/Add_output_0",
            ],
            outputs=[r1.output[0]],
            name=p + "/SelfAttnApply",
            domain="com.sglang",
        )
    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return len(replace_map)


def rewrite_nonlin_attn_apply(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    prefixes = [
        n.name[: -len("/Mul_4")]
        for n in g.node
        if n.name.endswith("/nonlin_attention/Mul_4")
    ]
    replace_map = {}
    for p in prefixes:
        m4 = by_name[p + "/Mul_4"]
        layer_pfx = p.rsplit("/", 1)[0]
        replace_map[id(m4)] = helper.make_node(
            "NonlinAttnApply",
            inputs=[
                layer_pfx + "/self_attn_weights/Softmax_output_0",
                p + "/in_proj/Add_output_0",
            ],
            outputs=[m4.output[0]],
            name=p + "/NonlinAttnApply",
            domain="com.sglang",
        )
    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return len(replace_map)


def rewrite_convnext(m: onnx.ModelProto) -> int:
    g = m.graph
    inits, consts = build_const_map(g)
    by_name = {n.name: n for n in g.node}

    def val(k: str):
        return inits.get(k, consts.get(k))

    reshape_out = by_name.get("/encoder_embed/Reshape")
    if not reshape_out:
        return 0
    x_in = "/encoder_embed/conv/9/Sub_3_output_0"
    dw_w = np.ascontiguousarray(
        np.transpose(
            inits["encoder_embed.convnext.depthwise_conv.weight"][:, 0], (1, 2, 0)
        ),
        dtype=np.float32,
    )
    dw_b = np.ascontiguousarray(
        inits["encoder_embed.convnext.depthwise_conv.bias"], dtype=np.float32
    )
    pw1_w = np.ascontiguousarray(
        inits["encoder_embed.convnext.pointwise_conv1.weight"].reshape(384, 128),
        dtype=np.float32,
    )
    pw1_b = np.ascontiguousarray(
        inits["encoder_embed.convnext.pointwise_conv1.bias"], dtype=np.float32
    )
    pw2_w = np.ascontiguousarray(
        inits["encoder_embed.convnext.pointwise_conv2.weight"].reshape(128, 384),
        dtype=np.float32,
    )
    pw2_b = np.ascontiguousarray(
        inits["encoder_embed.convnext.pointwise_conv2.bias"], dtype=np.float32
    )

    shift = float(val("/encoder_embed/convnext/activation/Constant_output_0"))
    slope = float(val("/encoder_embed/convnext/activation/Constant_4_output_0"))
    bias = float(val("/encoder_embed/convnext/activation/Constant_5_output_0"))

    new_inits = [
        numpy_helper.from_array(dw_w, name="sgl_cn_dww"),
        numpy_helper.from_array(dw_b, name="sgl_cn_dwb"),
        numpy_helper.from_array(pw1_w, name="sgl_cn_pw1w"),
        numpy_helper.from_array(pw1_b, name="sgl_cn_pw1b"),
        numpy_helper.from_array(pw2_w, name="sgl_cn_pw2w"),
        numpy_helper.from_array(pw2_b, name="sgl_cn_pw2b"),
    ]
    custom = helper.make_node(
        "ConvNeXt2dOut",
        inputs=[x_in] + [x.name for x in new_inits],
        outputs=[reshape_out.output[0]],
        name="/encoder_embed/ConvNeXt2dOut",
        domain="com.sglang",
        shift=shift,
        slope=slope,
        bias=bias,
    )
    new_nodes = [custom if id(n) == id(reshape_out) else n for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    return 1


def rewrite_swoosh(m: onnx.ModelProto, op_type: str) -> tuple[int, int]:
    g = m.graph
    inits, consts = build_const_map(g)
    const_vals = {
        k: float(v.reshape(-1)[0])
        for k, v in {**inits, **consts}.items()
        if v.size <= 2
    }
    by_out = {o: n for n in g.node for o in n.output}
    by_in: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        for inp in n.input:
            by_in.setdefault(inp, []).append(n)

    remove_ids = set()
    replacements = {}
    fused_a = 0
    fused_b = 0

    for n in g.node:
        if n.op_type != "Log":
            continue
        add1 = by_out.get(n.input[0])
        if not add1 or add1.op_type != "Add":
            continue
        exp_n = next(
            (
                by_out.get(inp)
                for inp in add1.input
                if by_out.get(inp) and by_out[inp].op_type == "Exp"
            ),
            None,
        )
        if not exp_n:
            continue
        src_exp = by_out.get(exp_n.input[0])

        if src_exp and src_exp.op_type == "Sub":
            x_name = src_exp.input[0]
            shift = const_vals.get(src_exp.input[1])
            c_cast = by_in.get(n.output[0], [None])[0]
            if not c_cast or c_cast.op_type != "Cast":
                continue
            eqs = [c for c in by_in.get(c_cast.output[0], []) if c.op_type == "Equal"]
            if not eqs:
                continue
            whs = by_in.get(eqs[0].output[0], [])
            if not whs or whs[0].op_type != "Where":
                continue
            s1s = by_in.get(whs[0].output[0], [])
            if not s1s or s1s[0].op_type != "Sub":
                continue
            c_s1 = s1s[0]
            c_mul = by_out.get(c_s1.input[1])
            if not c_mul or c_mul.op_type != "Mul":
                continue
            slope = const_vals.get(c_mul.input[1])
            s2s = by_in.get(c_s1.output[0], [])
            if not s2s or s2s[0].op_type != "Sub":
                continue
            c_s2 = s2s[0]
            bias = const_vals.get(c_s2.input[1])
            if shift is None or slope is None or bias is None:
                continue
            for rn in [src_exp, c_mul, exp_n, add1, n, c_cast, eqs[0], whs[0], c_s1]:
                remove_ids.add(id(rn))
            replacements[id(c_s2)] = helper.make_node(
                op_type,
                inputs=[x_name],
                outputs=[c_s2.output[0]],
                name=n.name + "_fused",
                domain="com.sglang",
                shift=float(shift),
                slope=float(slope),
                bias=float(bias),
            )
            fused_a += 1

        elif src_exp and src_exp.op_type == "Neg":
            abs_n = by_out.get(src_exp.input[0])
            sub1 = by_out.get(abs_n.input[0]) if abs_n else None
            sub0 = by_out.get(sub1.input[1]) if sub1 and len(sub1.input) > 1 else None
            if not (abs_n and sub1 and sub0 and sub0.op_type == "Sub"):
                continue
            x_name = sub0.input[0]
            shift = const_vals.get(sub0.input[1])
            maxs = [c for c in by_in.get(sub0.output[0], []) if c.op_type == "Max"]
            adds_after_log = by_in.get(n.output[0], [])
            add_out = (
                adds_after_log[0]
                if adds_after_log and adds_after_log[0].op_type == "Add"
                else None
            )
            sub2s = by_in.get(add_out.output[0], []) if add_out else []
            sub2 = sub2s[0] if sub2s and sub2s[0].op_type == "Sub" else None
            sub3s = by_in.get(sub2.output[0], []) if sub2 else []
            sub3 = sub3s[0] if sub3s and sub3s[0].op_type == "Sub" else None
            mul_n = by_out.get(sub2.input[1]) if sub2 else None
            if not (
                maxs and add_out and sub2 and sub3 and mul_n and mul_n.op_type == "Mul"
            ):
                continue
            slope = const_vals.get(mul_n.input[1]) or const_vals.get(mul_n.input[0])
            bias = const_vals.get(sub3.input[1])
            if shift is None or slope is None or bias is None:
                continue
            for rn in [
                sub0,
                mul_n,
                maxs[0],
                sub1,
                abs_n,
                src_exp,
                exp_n,
                add1,
                n,
                add_out,
                sub2,
            ]:
                remove_ids.add(id(rn))
            replacements[id(sub3)] = helper.make_node(
                op_type,
                inputs=[x_name],
                outputs=[sub3.output[0]],
                name=n.name + "_fused",
                domain="com.sglang",
                shift=float(shift),
                slope=float(slope),
                bias=float(bias),
            )
            fused_b += 1

    new_nodes = []
    for n in g.node:
        nid = id(n)
        if nid in replacements:
            new_nodes.append(replacements[nid])
        elif nid not in remove_ids:
            new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    return fused_a, fused_b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Source X-ASR int8 encoder ONNX path")
    ap.add_argument("--out", required=True, help="Output fused encoder ONNX path")
    ap.add_argument(
        "--no-attn-apply",
        action="store_true",
        help="Skip SelfAttnApply/NonlinAttnApply",
    )
    ap.add_argument(
        "--exact-swoosh",
        action="store_true",
        help="Use exact Swoosh instead of SwooshFast",
    )
    args = ap.parse_args()

    src_path = Path(args.src)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m = onnx.load(str(src_path))
    orig_nodes = len(m.graph.node)

    n_conv = rewrite_conv_core(m, fast_simd=not args.exact_swoosh)
    n_rel = rewrite_relpos_softmax(m)
    n_cn = rewrite_convnext(m)
    n_sa = 0 if args.no_attn_apply else rewrite_self_attn_apply(m)
    n_nl = 0 if args.no_attn_apply else rewrite_nonlin_attn_apply(m)
    fa, fb = rewrite_swoosh(m, "Swoosh" if args.exact_swoosh else "SwooshFast")
    del_n, del_i = prune_dead(m.graph)

    if all(opset.domain != "com.sglang" for opset in m.opset_import):
        m.opset_import.append(helper.make_opsetid("com.sglang", 1))

    onnx.save(m, str(out_path))
    print(
        f"fused {src_path.name}: nodes {orig_nodes} -> {len(m.graph.node)} "
        f"(conv={n_conv}, relpos={n_rel}, convnext={n_cn}, self_attn={n_sa}, "
        f"nonlin_attn={n_nl}, swoosh={fa}+{fb}, pruned_nodes={del_n}, pruned_inits={del_i})"
    )


if __name__ == "__main__":
    main()
