# Offline DFlash 2 acceptance of Qwen4-35B-A3B's drafter under several tap forms, from forced fp32 goldens whose H.L{l}
# cover every row (prompt.ids = the first id). python tapform.py <tree> <export> <drafter> <golden dir> <forced dir> keys...
import os, sys, json, importlib.util, torch
tree, TE, DR, GD, FD = sys.argv[1:6]
keys = sys.argv[6:]
sys.path.insert(0, os.path.join(tree, "tools/oracle"))
def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(tree, "tools/oracle", name + ".py"))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
acc = load("dflash_accept"); acc._load_deps(); ref = acc.ref; q4 = load("qwen4exp_ref")
from safetensors import safe_open
torch.set_grad_enabled(False)
cfg = json.load(open(os.path.join(TE, "config.json"))); tcj = cfg.get("text_config", cfg)
H, HC, eps = tcj["hidden_size"], tcj.get("hc_count", 4), tcj["rms_norm_eps"]
taps = [19, 23, 27, 31, 35]
ck = q4.Ckpt(TE); P = q4.lm_prefix(ck.keys())
def hcw(base):
    g = lambda n: ck.get(base + n).float()
    return g(".hc_norm.weight"), g(".input_mix_weight_down.weight"), g(".input_mix_weight_up.weight")
fin = hcw(P + "hyper_connection_mixer")
nxt = {l: hcw(P + f"layers.{l + 1}.attn_hyper_connection") for l in taps}
def mix(Hs, w):
    return q4.gated_residual(Hs.float(), w[0], w[1], w[2], None, HC, H, eps).to(torch.bfloat16)
embed, head_w = ref.read_target_embed_head(TE)
d = ref.load_drafter(DR, embed=embed, lm_head=head_w)
head = acc.Head(head_w)
costs = [0.0, 1, 1.18, 1.38, 1.53, 1.73, 1.87, 2.01, 2.22]
forms = ["mean", "final_mix", "next_attn_mix", "s0", "mean_prev"]
tot = {f: [0, 0] for f in forms}
for k in keys:
    with safe_open(os.path.join(GD, k + ".golden.safetensors"), "pt") as s:
        Hl = {l: s.get_tensor(f"H.L{l}") for l in sorted({t + o for t in taps for o in (-1, 0, 1)})}
        lg = s.get_tensor("logits")
    pr = [int(x) for x in open(os.path.join(FD, k + ".prompt.ids")).read().split()]
    ids = pr + [int(x) for x in open(os.path.join(FD, k + ".force.ids")).read().split()]
    n = len(ids); A = Hl[taps[0]].shape[0]; f0 = n - A   # rows f0 .. n-1 recorded (f0 = 1)
    g = lg[:, :acc.VOCAB_USED].argmax(-1)                  # logits rows 0 .. n-1 (row t: the id after t)
    n_prompt = len(pr)
    greedy = torch.full((A,), -1, dtype=torch.long)
    greedy[:] = g[f0:n]
    lu = lg[f0:n, :acc.VOCAB_USED].float()                 # the sampled stats' top 64 and log-sum-exp, rows as greedy
    tv, ti = lu.topk(64, -1)
    lse = torch.logsumexp(lu.double(), -1).float()
    for form in forms:
        def tap(l):
            if form == "mean": return Hl[l].unflatten(-1, (HC, H)).float().mean(-2).to(torch.bfloat16)
            if form == "mean_prev": return Hl[l - 1].unflatten(-1, (HC, H)).float().mean(-2).to(torch.bfloat16)
            if form == "mean_next": return Hl[l + 1].unflatten(-1, (HC, H)).float().mean(-2).to(torch.bfloat16)
            if form == "final_mix": return mix(Hl[l], fin)
            if form == "next_attn_mix": return mix(Hl[l], nxt[l])
            return Hl[l].unflatten(-1, (HC, H))[:, int(form[1])].contiguous()
        dump = {"taps": {l: tap(l) for l in taps}, "tap_from": f0, "n": n, "n_prompt": n_prompt,
                "ids": torch.tensor(ids), "greedy": greedy, "top_ids": ti, "top_logits": tv, "lse": lse, "name": k}
        res, agree = acc.run_source(d, head, dump, [7], {"bf16": None}, 16, whole_block=True, costs=costs)
        r = res["bf16"]["7"]
        e = acc.pool([res["bf16"]], [7])["7"]["E"]
        print(f"{k} {form}: E7 {e:.3f} (accepted {r['accepted']}, counted {r['counted']}, anchors {r['rows']})", flush=True)
