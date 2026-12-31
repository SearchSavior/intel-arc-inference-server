#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano's Pixtral image path on the CPU, as mistral-common and vLLM run it for the checkpoint: the reference
the engine's image preprocessing (src/model/mistral5/picture.cc) and the card's vision tower
(src/model/mistral5/tower.cc, tests/model/mistral5/mistral5_vision_test.cc) are held to.

    mistral5_vision_ref.py --weights <snapshot dir> [--out DIR] [--cases tile,small,wide,tall,screen]
                           [--threads N]

Needs torch, safetensors, numpy; no card. `--weights` is the snapshot directory of
urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound or mistralai/NemoChonk-Nano-95B-A7B-Preview: its
consolidated.safetensors.index.json names the shard holding vision_encoder.*, pre_mm_projector_norm.*, patch_merger.*
and vision_language_adapter.*; only those 276 BF16 tensors are read.

Two runs per case: fp32 (the bf16 weights widened, float32 resized pixels), the reference; and bf16 as the served
model runs it (weights and activations bf16, rotary frequencies fp32, exact-bf16 GEMMs via cpu_bf16.py). Per case,
under <OUT>/<case>/ ($B70_DATA/oracle-out/mistral5-vision by default):

    case.json       name, image [width, height], resized [height, width], grid [1, rows, cols] (patches),
                    patches (rows * cols), tokens (patches / 4), source, files
    rgb.u8          input RGB8 pixels [height][width][3]
    patches.f32     normalised patches [patches][588] fp32 (raster order, [3][14][14] per patch)
    patches.bf16    the same rounded to bf16: what the card's tower takes
    embed.f32       after patch_conv + ln_pre, [patches][2048]
    block0.f32 block10.f32 block20.f32 last.f32   after those transformer layers, [patches][2048]
    merged.f32      after pre_mm_projector_norm + 2x2 patch_merger, [tokens][2048]
    out.f32         after vision_language_adapter (w_in -> GELU -> w_out), [tokens][3072]
    embed.bf16 block0.bf16 block10.bf16 block20.bf16 last.bf16 merged.bf16 out.bf16   the bf16 run's
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402

DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
DEFAULT_CASES = {
    "tile": (28, 28),
    "small": (130, 70),
    "wide": (640, 160),
    "tall": (160, 640),
    "screen": (1920, 1080),
}
STAGES = ("embed", "block0", "block10", "block20", "last", "merged", "out")


def synthetic_rgb(w, h, seed):
    """Deterministic screenshot-like RGB8 image [h, w, 3] with panels, stripes, gradient and mild noise."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    img = (235.0 - 40.0 * xs * ys * np.array([1.0, 0.6, 0.2], dtype=np.float32)).astype(np.int16)
    img[:, : max(1, w // 5)] = (32, 36, 60)
    y0, y1 = h // 10, max(h // 10 + 1, h // 3)
    x0, x1 = w // 4, max(w // 4 + 1, w - max(1, w // 20))
    img[y0:y1, x0:x1] = (250, 250, 252)
    for r in range(y0 + 2, y1, max(1, min(7, h // 6 + 1))):
        img[r : r + 1, x0 + 2 : max(x0 + 3, x1 - 2)] = (25, 30, 35)
    cy, cx = (2 * h) // 3, (2 * w) // 3
    rad = max(2, min(h, w) // 5)
    yy, xx = np.ogrid[:h, :w]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad] = (200, 60, 50)
    img += rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    return np.clip(img, 0, 255).astype(np.uint8)


def area_axis(src_n, dst_n):
    scale = src_n / dst_n
    idx_list, wt_list = [], []
    if src_n >= dst_n:
        for dx in range(dst_n):
            fsx1 = dx * scale
            fsx2 = fsx1 + scale
            cell = min(scale, src_n - fsx1)
            sx1 = math.ceil(fsx1)
            sx2 = min(math.floor(fsx2), src_n - 1)
            sx1 = min(sx1, sx2)
            idx, wt = [], []
            if sx1 - fsx1 > 1e-3:
                idx.append(max(0, sx1 - 1))
                wt.append(np.float32(min(min(sx1 - fsx1, 1.0), cell) / cell))
            for sx in range(sx1, sx2):
                idx.append(sx)
                wt.append(np.float32(1.0 / cell))
            if fsx2 - sx2 > 1e-3:
                idx.append(sx2)
                wt.append(np.float32(min(min(fsx2 - sx2, 1.0), cell) / cell))
            idx_list.append(idx)
            wt_list.append(wt)
    else:
        inv_scale = dst_n / src_n
        for dx in range(dst_n):
            sx = math.floor(dx * scale)
            fx = (dx + 1) - (sx + 1) * inv_scale
            fx = 0.0 if fx <= 0.0 else fx - math.floor(fx)
            if sx < 0:
                fx, sx = 0.0, 0
            if sx >= src_n - 1:
                fx, sx = 0.0, src_n - 1
            if fx != 0.0:
                idx_list.append([sx, min(sx + 1, src_n - 1)])
                wt_list.append([np.float32(1.0 - fx), np.float32(fx)])
            else:
                idx_list.append([sx])
                wt_list.append([np.float32(1.0)])
    return idx_list, wt_list


def resize_area_f32(rgb_u8, out_h, out_w):
    """OpenCV cv2.resize(..., INTER_AREA) on float32 pixels, using cv2 when installed and an exact numpy port otherwise."""
    try:
        import cv2
        return cv2.resize(rgb_u8.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA)
    except ImportError:
        pass
    h, w, _ = rgb_u8.shape
    src = rgb_u8.astype(np.float32)
    if w != out_w:
        idx_x, wt_x = area_axis(w, out_w)
        mid = np.zeros((h, out_w, 3), dtype=np.float32)
        for dx, (ix, wx) in enumerate(zip(idx_x, wt_x)):
            for i, a in zip(ix, wx):
                mid[:, dx, :] += src[:, i, :] * a
    else:
        mid = src
    if h == out_h:
        return mid
    idx_y, wt_y = area_axis(h, out_h)
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    for dy, (iy, wy) in enumerate(zip(idx_y, wt_y)):
        for i, a in zip(iy, wy):
            out[dy, :, :] += mid[i, :, :] * a
    return out


def preprocess(rgb_u8, patch_size, merge_size, max_image_size):
    """mistral-common ImageEncoder sizing, INTER_AREA float32 resize, CLIP normalize, raster patches."""
    h, w, _ = rgb_u8.shape
    ratio = max(h / max_image_size, w / max_image_size)
    if ratio > 1.0:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    tile = patch_size * merge_size
    cols = (w - 1) // tile + 1
    rows = (h - 1) // tile + 1
    out_h, out_w = rows * tile, cols * tile
    resized = resize_area_f32(rgb_u8, out_h, out_w)
    normed = np.divide(resized, np.float32(255.0), dtype=np.float32)
    normed -= np.asarray(DATASET_MEAN, dtype=np.float32)
    normed /= np.asarray(DATASET_STD, dtype=np.float32)
    gh, gw = out_h // patch_size, out_w // patch_size
    # [gh, p, gw, p, 3] -> [gh, gw, 3, p, p] -> [gh * gw, 3 * p * p]
    patches = normed.reshape(gh, patch_size, gw, patch_size, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, -1)
    return torch.from_numpy(np.ascontiguousarray(patches)), (1, gh, gw)


def load_vision_state(snapshot):
    idx_path = os.path.join(snapshot, "consolidated.safetensors.index.json")
    if os.path.exists(idx_path):
        wm = json.load(open(idx_path))["weight_map"]
        shards = sorted({os.path.join(snapshot, f) for k, f in wm.items() if k.startswith(PREFIXES)})
    else:
        shards = [os.path.join(snapshot, "consolidated.safetensors")]
    state = {}
    for fn in shards:
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                if k.startswith(PREFIXES):
                    state[k] = f.get_tensor(k)
    if not state:
        sys.exit(f"no vision tensors in {snapshot}")
    return state


def rms_norm(x, weight, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def precompute_freqs_2d(gh, gw, head_dim, theta):
    """vLLM Pixtral precompute_freqs_cis_2d: even freqs on height, odd freqs on width, interleaved complex pairs."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs_h = freqs[0::2]   # [head_dim / 4]
    freqs_w = freqs[1::2]   # [head_dim / 4]
    rows = torch.arange(gh, dtype=torch.float32).repeat_interleave(gw)
    cols = torch.arange(gw, dtype=torch.float32).repeat(gh)
    angles = torch.cat([torch.outer(rows, freqs_h), torch.outer(cols, freqs_w)], dim=-1)  # [N, head_dim / 2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Complex interleaved rotation on [N, heads, head_dim] with cos/sin [N, head_dim / 2] in fp32."""
    dtype = x.dtype
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = xf[..., 0], xf[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    out = torch.stack([a * c - b * s, b * c + a * s], dim=-1).reshape_as(x)
    return out.to(dtype)


def run_tower(patches, grid, state, vcfg, eps, dtype):
    _, gh, gw = grid
    n = gh * gw
    heads = int(vcfg["num_attention_heads"])
    hidden = int(vcfg["hidden_size"])
    head_dim = hidden // heads
    layers = int(vcfg["num_hidden_layers"])
    theta = float(vcfg["rope_theta"])
    merge = int(vcfg["spatial_merge_size"])
    gelu_approx = "tanh" if vcfg.get("projector_gelu_tanh_approximate", False) else "none"

    w = {k: v.to(dtype) for k, v in state.items()}
    cos, sin = precompute_freqs_2d(gh, gw, head_dim, theta)
    got = {}
    with torch.no_grad():
        x = F.linear(patches.to(dtype), w["vision_encoder.patch_conv.weight"].reshape(hidden, -1))
        x = rms_norm(x, w["vision_encoder.ln_pre.weight"], eps)
        got["embed"] = x.detach()

        for l in range(layers):
            p = f"vision_encoder.transformer.layers.{l}."
            h = rms_norm(x, w[p + "attention_norm.weight"], eps)
            q = F.linear(h, w[p + "attention.wq.weight"]).view(n, heads, head_dim)
            k = F.linear(h, w[p + "attention.wk.weight"]).view(n, heads, head_dim)
            v = F.linear(h, w[p + "attention.wv.weight"]).view(n, heads, head_dim)
            q = apply_rope(q, cos, sin).transpose(0, 1).unsqueeze(0)   # [1, heads, N, hd]
            k = apply_rope(k, cos, sin).transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (head_dim ** -0.5)
            attn = torch.softmax(scores, dim=-1).to(dtype)
            ctx = torch.matmul(attn, v).squeeze(0).transpose(0, 1).contiguous().view(n, hidden)
            x = x + F.linear(ctx, w[p + "attention.wo.weight"])

            h = rms_norm(x, w[p + "ffn_norm.weight"], eps)
            gate = F.linear(h, w[p + "feed_forward.w1.weight"])
            up = F.linear(h, w[p + "feed_forward.w3.weight"])
            mlp = F.linear(F.silu(gate) * up, w[p + "feed_forward.w2.weight"])
            x = x + mlp

            if l in (0, 10, 20):
                got[f"block{l}"] = x.detach()
            if l + 1 == layers:
                got["last"] = x.detach()

        x = rms_norm(x, w["pre_mm_projector_norm.weight"], eps)
        # 2x2 channel-interleaved spatial merge: F.unfold produces [1, D * 4, (gh/2)*(gw/2)]
        unfolded = F.unfold(x.transpose(0, 1).reshape(1, hidden, gh, gw), kernel_size=merge, stride=merge)
        x = unfolded.squeeze(0).transpose(0, 1).contiguous()
        x = F.linear(x, w["patch_merger.merging_layer.weight"])
        got["merged"] = x.detach()

        x = F.gelu(F.linear(x, w["vision_language_adapter.w_in.weight"]), approximate=gelu_approx)
        x = F.linear(x, w["vision_language_adapter.w_out.weight"])
        got["out"] = x.detach()
    return got


def bf16_bytes(t):
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def distance(x, want):
    cos = F.cosine_similarity(x.double(), want.double(), dim=1)
    return f"{1 - cos.mean():.2e} / {1 - cos.min():.2e} / {(x - want).abs().max():.4g} ({want.abs().max():.3g})"


def main():
    ap = argparse.ArgumentParser(description="Mistral 5 Nano Pixtral vision reference on CPU")
    ap.add_argument("--weights", required=True, help="Mistral 5 snapshot directory")
    ap.add_argument("--out", default=os.path.join(os.environ.get("B70_DATA", "."), "oracle-out", "mistral5-vision"))
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    spec = importlib.util.spec_from_file_location("cpu_bf16", os.path.join(_HERE, "cpu_bf16.py"))
    cpu_bf16 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpu_bf16)
    cpu_bf16.install(True)

    params = json.load(open(os.path.join(args.weights, "params.json")))
    vcfg = params["vision_encoder"]
    eps = float(params["norm_eps"])
    p = int(vcfg["patch_size"])
    m = int(vcfg["spatial_merge_size"])
    max_sz = int(vcfg.get("max_image_size", vcfg["image_size"]))

    state = load_vision_state(args.weights)
    print(f"{args.weights}: {len(state)} vision tensors (bf16)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    lines = ["per stage: 1 - mean row cosine / 1 - worst row cosine / largest difference (fp32 max |x|)"]

    for name in [c for c in args.cases.split(",") if c]:
        w, h = DEFAULT_CASES[name]
        rgb = synthetic_rgb(w, h, seed=len(name) * 101 + w)
        patches, grid = preprocess(rgb, p, m, max_sz)
        t, gh, gw = grid
        n, tokens = t * gh * gw, (t * gh * gw) // (m * m)
        print(f"{name}: image {w}x{h} -> resized {gw * p}x{gh * p}, grid {gh} x {gw} = {n} patches, {tokens} tokens",
              flush=True)
        got32 = run_tower(patches, grid, state, vcfg, eps, torch.float32)
        got16 = run_tower(patches.to(torch.bfloat16), grid, state, vcfg, eps, torch.bfloat16)
        lines.append(f"{name}: grid {gh} x {gw}")
        for st in STAGES:
            line = f"  {st:7s} {distance(got16[st].float(), got32[st].float())}"
            lines.append(line)
            print(line, flush=True)
        if not all(torch.isfinite(v).all() for v in got32.values()):
            sys.exit(f"{name}: non-finite reference tensor")

        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        files = {
            "rgb.u8": np.ascontiguousarray(rgb).tobytes(),
            "patches.f32": patches.float().contiguous().numpy().tobytes(),
            "patches.bf16": bf16_bytes(patches),
        }
        for st in STAGES:
            files[f"{st}.f32"] = got32[st].float().contiguous().numpy().tobytes()
            files[f"{st}.bf16"] = bf16_bytes(got16[st])
        for fn, data in files.items():
            with open(os.path.join(d, fn), "wb") as f:
                f.write(data)
        json.dump(
            {
                "name": name,
                "image": [w, h],
                "resized": [gh * p, gw * p],
                "grid": [t, gh, gw],
                "patches": n,
                "tokens": tokens,
                "source": "synthetic",
                "torch": torch.__version__,
                "files": sorted(files),
            },
            open(os.path.join(d, "case.json"), "w"),
            indent=1,
        )
        with open(os.path.join(args.out, "distances.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
