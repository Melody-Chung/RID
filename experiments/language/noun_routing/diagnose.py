"""noun_routing (GPU, one model): where is the object noun lost between the prompt and the action?

For every saved state and every object noun ("own" phrasing of prompt_steering D), with K shared noises:
  behaviour      which object the first 10 predicted steps aim at (prompt_steering D metric)
  attention      action tokens -> prefix token groups, per layer (heads, 10 denoising steps, action queries averaged)
  grounding      noun tokens -> base-camera patches inside the prefix; action tokens -> object patches
  probe vectors  base / wrist image-token values per layer (for a leave-one-seed-out noun classifier, analyze.py)
  patching       decode with a mixed key/value cache (prompt A <-> B): text only, image only, 3-layer bands
  interventions  attention bias on the noun / all text tokens; extrapolated noun-induced change of the image tokens

Attention is recorded by swapping gemma.Attention for a copy that also returns the probabilities through the
scanned key/value-cache output (and reads an optional additive logit bias on the prefix keys from the cache input),
so OpenPI itself is unchanged. Decoding is checked against the backend's denoise and OpenPI's sampler.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

REC = {"n_text": 48, "n_img": 256, "H": 50}       # set from the model before the first trace
GROUPS = ("base image", "wrist image", "BOS", "noun", "other prompt words", "rest of text")
BANDS = [(i, i + 3) for i in range(0, 18, 3)]
MUTE = -30.0


def install_recording_attention():
    import einops
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from jaxtyping import config as jt_config
    from openpi.models import gemma, lora

    # The recorded probabilities ride along in the key/value-cache output, which openpi's jaxtyping annotation of
    # gemma.Module does not allow for; the annotations are checks only (no effect on the computation).
    jt_config.update("jaxtyping_disable", True)

    # Modified from gemma.Attention in OpenPI (src/openpi/models/gemma.py): also returns the attention, and takes a bias on the logits.
    # Copyright 2024 Big Vision Authors. Apache License 2.0, see licenses/OpenPI-LICENSE.
    class AttentionRec(gemma.Attention):
        @nn.compact
        def __call__(self, xs, positions, attn_mask, kv_cache):
            # Same computation as gemma.Attention; additions are marked "noun_routing".
            assert all(config.head_dim == self.configs[0].head_dim for config in self.configs)
            assert all(config.num_heads == self.configs[0].num_heads for config in self.configs)
            assert all(config.num_kv_heads == self.configs[0].num_kv_heads for config in self.configs)
            dtype = next(x.dtype for x in xs if x is not None)
            qkvs = []
            for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
                if x is None:
                    continue
                if config.num_kv_heads == config.num_heads:
                    qkv_einsum = lora.Einsum(
                        shape=(3, config.num_heads, config.width, config.head_dim), name=gemma._name("qkv_einsum", i),
                        init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                        lora_config=config.lora_configs.get("attn"))
                    qkvs.append(qkv_einsum("BSD,3KDH->3BSKH", x))
                else:
                    q_einsum = lora.Einsum(
                        shape=(config.num_heads, config.width, config.head_dim), name=gemma._name("q_einsum", i),
                        init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                        lora_config=config.lora_configs.get("attn"))
                    q = q_einsum("BTD,NDH->BTNH", x)
                    kv_einsum = lora.Einsum(
                        shape=(2, config.num_kv_heads, config.width, config.head_dim), name=gemma._name("kv_einsum", i),
                        init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                        lora_config=config.lora_configs.get("attn"))
                    k, v = kv_einsum("BSD,2KDH->2BSKH", x)
                    qkvs.append((q, k, v))
            q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))
            q = gemma._apply_rope(q, positions=positions)
            q *= self.configs[0].head_dim ** -0.5
            k = gemma._apply_rope(k, positions=positions)
            assert q.dtype == k.dtype == v.dtype == dtype
            bias = None
            if kv_cache is not None:
                cache_k, cache_v = kv_cache[0], kv_cache[1]
                if len(kv_cache) > 2 and isinstance(kv_cache[2], dict) and "bias" in kv_cache[2]:
                    bias = kv_cache[2]["bias"]                          # noun_routing: (B, S_prefix) logit bias
                k = jnp.concatenate([cache_k, k], axis=1)
                v = jnp.concatenate([cache_v, v], axis=1)
            q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.configs[0].num_kv_heads)
            logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32)
            if bias is not None:                                        # noun_routing
                pad = jnp.zeros(bias.shape[:-1] + (k.shape[1] - bias.shape[-1],), logits.dtype)
                logits = logits + jnp.concatenate([bias.astype(logits.dtype), pad], -1)[:, None, None, None, :]
            if attn_mask.shape != (q.shape[0], 1, q.shape[1], k.shape[1]):
                raise ValueError(f"Attention mask with shape {attn_mask.shape} but shapes for q and k are: "
                                 f"{q.shape} and {k.shape}")
            big_neg = -2.3819763e38
            masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, big_neg)
            probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)
            # noun_routing: record (heads flattened to K*G)
            p32 = einops.rearrange(probs, "B K G T S -> B (K G) T S").astype(jnp.float32)
            nt, ni = REC["n_text"], REC["n_img"]
            if kv_cache is None:            # prefix pass: T == S == prefix length (images first, text last)
                rec = {"txt_img": p32[:, :, -nt:, :ni],
                       "img_txt": p32[:, :, :2 * ni, -nt:].sum(-1).mean(-1)}
            else:                           # suffix pass: the action queries are the last H tokens
                rec = {"act": p32[:, :, -REC["H"]:, :].mean(-2)}
            encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v)
            encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")
            out = []
            start = 0
            for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
                if x is not None:
                    end = start + x.shape[1]
                    out_einsum = lora.Einsum(
                        shape=(config.num_heads, config.head_dim, config.width), name=gemma._name("attn_vec_einsum", i),
                        init_fn=nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                        lora_config=config.lora_configs.get("attn"))
                    out.append(out_einsum("BTNH,NHD->BTD", encoded[:, start:end]))
                    start = end
                else:
                    out.append(None)
            return out, (k, v, rec)

    gemma.Attention = AttentionRec


def build_fns(model, num_steps):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_mod
    from openpi.models.pi0 import make_attn_mask

    graph, state = nnx.split(model)
    H = model.action_horizon

    def prefix_fn(state, observation):
        policy = nnx.merge(graph, state)
        observation = model_mod.preprocess_observation(None, observation, train=False)
        prefix, mask, ar = policy.embed_prefix(observation)
        _, (k, v, rec) = policy.PaliGemma.llm([prefix, None], mask=make_attn_mask(mask, ar),
                                              positions=jnp.cumsum(mask, axis=1) - 1)
        return k, v, mask, rec

    def decode_fn(state, observation, k, v, mask, bias, x):
        policy = nnx.merge(graph, state)
        observation = model_mod.preprocess_observation(None, observation, train=False)
        B = x.shape[0]
        k = jnp.broadcast_to(k, (k.shape[0], B) + k.shape[2:])
        v = jnp.broadcast_to(v, (v.shape[0], B) + v.shape[2:])
        mask = jnp.broadcast_to(mask, (B, mask.shape[1]))
        bias = jnp.broadcast_to(bias, (bias.shape[0], B, bias.shape[2]))
        cache = (k, v, {"bias": bias})

        def velocity(x, t):
            suffix = policy.embed_suffix(observation, x, jnp.full((B,), t))
            tokens, valid, ar = suffix[:3]
            attn = jnp.concatenate([jnp.broadcast_to(mask[:, None, :], (B, tokens.shape[1], mask.shape[1])),
                                    make_attn_mask(valid, ar)], axis=-1)
            kwargs = {"adarms_cond": [None, suffix[3]]} if len(suffix) == 4 else {}
            (_, out), (_, _, rec) = policy.PaliGemma.llm(
                [None, tokens], mask=attn, kv_cache=cache,
                positions=mask.sum(-1)[:, None] + jnp.cumsum(valid, axis=-1) - 1, **kwargs)
            return policy.action_out_proj(out[:, -H:]), rec["act"].mean(1)      # (L, heads, S_total)

        dt = 1.0 / num_steps
        vel, acc = velocity(x, 1.0)
        x = x - dt * vel
        acc = acc / num_steps

        def step(i, carry):
            x, acc = carry
            vel, a = velocity(x, 1.0 - i * dt)
            return x - dt * vel, acc + a / num_steps

        return jax.lax.fori_loop(1, num_steps, step, (x, acc))

    return state, jax.jit(prefix_fn), jax.jit(decode_fn)


def text_roles(tok, prompt, noun, pi05, ids, n_valid):
    """Token index spans of BOS / noun / other prompt words / rest, checked against the model's own token ids."""
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    i0 = cleaned.index(noun)
    enc = lambda s: tok.encode(s, add_bos=True)
    for pre in ("", "Task: "):                      # pi0 / older pi0.5 format, then the "Task: ..., State: ..." one
        parts = [enc(pre + cleaned[:i0].rstrip()), enc(pre + cleaned[:i0 + len(noun)]), enc(pre + cleaned)]
        if all(list(ids[:len(p)]) == list(p) for p in parts):
            break
    else:
        raise RuntimeError(f"token span check failed for '{prompt}' / '{noun}': {list(ids[:12])}")
    a, b, c = (len(p) for p in parts)
    role = np.full(len(ids), -1)
    role[0] = 2
    role[1:a] = 4
    role[a:b] = 3
    role[b:c] = 4
    role[c:n_valid] = 5
    return role, b - a


def object_patches(pix, nb=1):
    """Flat 16x16 patch indices of the (2nb+1)^2 neighbourhood around each object's projected position."""
    out = []
    for r, c in np.asarray(pix):
        pr, pc = int(r) // 14, int(c) // 14
        idx = [(i * 16 + j) for i in range(max(0, pr - nb), min(16, pr + nb + 1))
               for j in range(max(0, pc - nb), min(16, pc + nb + 1))]
        out.append(np.array(idx))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--states", default="runs/language/noun_routing/states/states.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json", help="direction_templates probe (mapper)")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--limit", type=int, default=0, help="first N states only (smoke)")
    p.add_argument("--skip-patch", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "raw.npz").exists() or (out / "summary.json").exists():
        raise SystemExit(f"{out} already has results; use a new --out")
    assert args.k % args.batch == 0, "--k must be a multiple of --batch"
    install_recording_attention()
    import jax.numpy as jnp
    from openpi.models.tokenizer import PaligemmaTokenizer
    from rid.pi0_libero import Pi0LiberoBackend
    from rid.mapper import NoiseMapper, calibrate

    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    model = backend.raw_model
    pi05 = bool(getattr(model, "pi05", False))
    H = backend.H
    tok = PaligemmaTokenizer(200 if pi05 else 48)._tokenizer
    mapper = NoiseMapper(calibrate(args.probe), H, backend.internal_dim)
    data = np.load(args.states, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    idx = list(range(len(meta)))[: args.limit or None]
    state_p, prefix_fn, decode_fn = build_fns(model, args.num_steps)
    nrow = min(H, 10)

    def obs_of(i, prompt):
        return {"observation/state": data["state"][i], "observation/image": data["image"][i],
                "observation/wrist_image": data["wrist"][i], "prompt": prompt}

    def run_prefix(ctx, single=False):
        # The backend computes the prefix at the full batch; bf16 results depend on the batch shape (keys differ by
        # up to ~0.5 between batch 1 and 16), so use the same batch and keep row 0. single=True gives the batch-1
        # prefix, used once per state as the numerical floor of a "prompt effect".
        if single:
            k, v, mask, rec = prefix_fn(state_p, ctx.payload.pi0_obs)
        else:
            k, v, mask, rec = prefix_fn(state_p, ctx.payload.rep)
            k, v, mask, rec = k[:, :1], v[:, :1], mask[:1], {kk: vv[:, :1] for kk, vv in rec.items()}
        return k, v, mask, {kk: np.asarray(vv, np.float32) for kk, vv in rec.items()}

    def decode(ctx, k, v, mask, bias, Z):
        xs, accs = [], []
        for s in range(0, len(Z), args.batch):
            x, acc = decode_fn(state_p, ctx.payload.rep, k, v, mask, bias, jnp.asarray(Z[s:s + args.batch]))
            xs.append(np.asarray(x, np.float32))
            accs.append(np.asarray(acc, np.float32))
        return np.concatenate(xs), np.mean(accs, 0)

    def aims(ctx, X, hand, objs):
        res = []
        for x in X:
            a = backend.to_env(x, ctx.state)
            d = np.array([mapper.predicted_motion(a[:nrow])[ax] for ax in ("x", "y")])
            rel = objs[:, :2] - hand[:2]
            cos = rel @ d / (np.linalg.norm(rel, axis=1) * np.linalg.norm(d) + 1e-9)
            res.append(int(np.argmax(cos)))
        return np.array(res)

    rec_prompt, rec_pair = [], []
    checks = {}
    t_start = time.monotonic()
    for n, i in enumerate(idx):
        m = meta[i]
        nouns, target = m["nouns"], m["target_noun"]
        hand, objs = np.asarray(m["hand_cm"]), np.asarray(m["objects_cm"])
        patches = object_patches(m["pix"])
        prompts = [m["language"].replace(target, w) for w in nouns]
        Z = backend.sample_noise(np.random.default_rng(1000 + i), args.k)
        P = {}
        for j, (w, p) in enumerate(zip(nouns, prompts)):
            ctx = backend.context(obs_of(i, p))
            if n == 0 and j == 0:
                backend.check_sampler(ctx)                                     # raises on mismatch with OpenPI
            k, v, mask, prec = run_prefix(ctx)
            L, S = k.shape[0], k.shape[2]
            ids = np.asarray(ctx.payload.pi0_obs.tokenized_prompt[0])
            nv = int(np.asarray(ctx.payload.pi0_obs.tokenized_prompt_mask[0]).sum())
            role, nlen = text_roles(tok, p, w, pi05, ids, nv)
            zero = jnp.zeros((L, 1, S), jnp.float32)
            X, att = decode(ctx, k, v, mask, zero, Z)
            P[j] = dict(ctx=ctx, k=k, v=v, mask=mask, X=X, role=role, nv=nv, nlen=nlen,
                        aim=aims(ctx, X, hand, objs))
            floor = (np.nan, np.nan)
            if w == target:                                                    # numerical floor (batch-1 prefix)
                k1, v1, m1, _ = run_prefix(ctx, single=True)
                X1, _ = decode(ctx, k1, v1, m1, zero, Z)
                floor = (float(np.linalg.norm((X1 - X)[:, :nrow, :7], axis=(1, 2)).mean()),
                         float((aims(ctx, X1, hand, objs) != aims(ctx, X, hand, objs)).mean()))
            if n == 0 and j == 0:
                X2, _ = decode(ctx, k, v, mask, zero, Z)
                checks["determinism_max_diff"] = float(np.abs(X2 - X).max())
                checks["vs_backend_denoise_max_diff"] = float(np.abs(backend.denoise(ctx, Z) - X).max())
                print(f"[noun_routing] checks {checks}", flush=True)
            # ---- attention groups (action queries), per layer and head
            n_img = REC["n_img"]
            text0 = S - REC["n_text"]
            grp = np.zeros((L, att.shape[1], len(GROUPS)), np.float32)
            grp[:, :, 0] = att[:, :, :n_img].sum(-1)
            grp[:, :, 1] = att[:, :, n_img:2 * n_img].sum(-1)
            for g in (2, 3, 4, 5):
                grp[:, :, g] = att[:, :, text0:S][:, :, role == g].sum(-1)
            base = att[:, :, :n_img].mean(1)                                  # (L, 256) heads averaged
            act_obj = np.stack([base[:, pt].sum(-1) for pt in patches], -1) / (base.sum(-1, keepdims=True) + 1e-12)
            # ---- prefix: noun tokens -> base patches
            nmap = prec["txt_img"][:, 0][:, :, role == 3, :].mean((1, 2))     # (L, 256)
            noun_obj = np.stack([nmap[:, pt].sum(-1) for pt in patches], -1) / (nmap.sum(-1, keepdims=True) + 1e-12)
            # ---- probe vectors: values of base / wrist image tokens
            vv = np.asarray(v, np.float32)[:, 0, :, 0, :]                     # (L, S, 256)
            probe = np.stack([vv[:, :n_img].mean(1), vv[:, n_img:2 * n_img].mean(1)], 1)
            rec_prompt.append(dict(state=i, noun=j, n_obj=len(nouns), is_target=w == target, aim=P[j]["aim"],
                                   act10=X[:, :nrow, :7], groups=grp, act_obj=act_obj, noun_obj=noun_obj,
                                   noun_map=nmap, img_txt=prec["img_txt"][:, 0].mean(-1), probe=probe,
                                   n_text=nv, noun_len=nlen, floor=np.array(floor), ntok_counts=np.bincount(role[role >= 0], minlength=6)))
        # ---- interventions (per prompt)
        mean_img_k = np.mean([np.asarray(P[j]["k"][:, :, :2 * REC["n_img"]], np.float32) for j in P], 0)
        mean_img_v = np.mean([np.asarray(P[j]["v"][:, :, :2 * REC["n_img"]], np.float32) for j in P], 0)
        ints = ["mute noun", "noun x4", "noun x16", "mute text", "image extrap 2", "image extrap 4"]
        for j in P:
            q = P[j]
            L, S = q["k"].shape[0], q["k"].shape[2]
            text0 = S - REC["n_text"]
            noun_idx = text0 + np.where(q["role"] == 3)[0]
            text_idx = text0 + np.where(q["role"] >= 2)[0]
            res_aim, res_d = [], []
            for name in ints:
                bias = np.zeros((L, 1, S), np.float32)
                kk, vv_ = q["k"], q["v"]
                if name == "mute noun":
                    bias[:, :, noun_idx] = MUTE
                elif name.startswith("noun x"):
                    bias[:, :, noun_idx] = np.log(float(name.split("x")[1]))
                elif name == "mute text":
                    bias[:, :, text_idx] = MUTE
                else:
                    alpha = float(name.split()[-1])
                    ni2 = 2 * REC["n_img"]
                    kk = jnp.asarray(q["k"]).at[:, :, :ni2].set(
                        jnp.asarray(mean_img_k + alpha * (np.asarray(q["k"][:, :, :ni2], np.float32) - mean_img_k),
                                    q["k"].dtype))
                    vv_ = jnp.asarray(q["v"]).at[:, :, :ni2].set(
                        jnp.asarray(mean_img_v + alpha * (np.asarray(q["v"][:, :, :ni2], np.float32) - mean_img_v),
                                    q["v"].dtype))
                X, _ = decode(q["ctx"], kk, vv_, q["mask"], jnp.asarray(bias), Z)
                res_aim.append(aims(q["ctx"], X, hand, objs))
                res_d.append(float(np.linalg.norm((X - q["X"])[:, :nrow, :7], axis=(1, 2)).mean()))
            rp = next(r for r in rec_prompt if r["state"] == i and r["noun"] == j)
            rp["int_aim"], rp["int_delta"] = np.stack(res_aim), np.array(res_d)
        # ---- patching (target <-> each other noun, both orders)
        if not args.skip_patch:
            jt = nouns.index(target)
            pairs = [(jt, j) for j in P if j != jt] + [(j, jt) for j in P if j != jt]
            variants = ["full", "text", "image"] + [f"img L{a}-{b - 1}" for a, b in BANDS] + \
                       [f"all L{a}-{b - 1}" for a, b in BANDS]
            for (ja, jb) in pairs:
                A, B = P[ja], P[jb]
                dB = (B["X"] - A["X"])[:, :nrow, :7]
                L, S = A["k"].shape[0], A["k"].shape[2]
                text0, ni2 = S - REC["n_text"], 2 * REC["n_img"]
                zero = jnp.zeros((L, 1, S), jnp.float32)
                same_len = A["nv"] == B["nv"]
                stats = []
                for var in variants:
                    kA, vA, kB, vB = A["k"], A["v"], B["k"], B["v"]
                    mask = A["mask"]
                    if var == "full":
                        kk, vv_, mask = kB, vB, B["mask"]
                    elif var == "text":
                        kk = kA.at[:, :, text0:].set(kB[:, :, text0:])
                        vv_ = vA.at[:, :, text0:].set(vB[:, :, text0:])
                        mask = B["mask"]
                    elif var == "image":
                        kk = kA.at[:, :, :ni2].set(kB[:, :, :ni2])
                        vv_ = vA.at[:, :, :ni2].set(vB[:, :, :ni2])
                    else:
                        lo, hi = (int(x) for x in var.split("L")[1].split("-"))
                        hi += 1
                        if var.startswith("img"):
                            kk = kA.at[lo:hi, :, :ni2].set(kB[lo:hi, :, :ni2])
                            vv_ = vA.at[lo:hi, :, :ni2].set(vB[lo:hi, :, :ni2])
                        elif same_len:
                            kk = kA.at[lo:hi].set(kB[lo:hi])
                            vv_ = vA.at[lo:hi].set(vB[lo:hi])
                        else:
                            stats.append([np.nan] * 6)
                            continue
                    X, _ = decode(A["ctx"], kk, vv_, mask, zero, Z)
                    aim = aims(A["ctx"], X, hand, objs)
                    dP = (X - A["X"])[:, :nrow, :7]
                    differ = A["aim"] != B["aim"]
                    stats.append([float((dP * dB).sum()), float((dB * dB).sum()), float(differ.sum()),
                                  float((aim[differ] == B["aim"][differ]).sum()), float((aim == jb).sum()),
                                  float(np.abs(X - B["X"]).max()) if var == "full" else np.nan])
                rec_pair.append(dict(state=i, a=ja, b=jb, b_is_target=jb == jt, same_len=same_len,
                                     stats=np.array(stats, np.float64)))
            checks.setdefault("full_patch_max_diff", 0.0)
            checks["full_patch_max_diff"] = max(checks["full_patch_max_diff"],
                                                max(r["stats"][0, 5] for r in rec_pair if r["state"] == i))
        el = time.monotonic() - t_start
        print(f"[noun_routing] state {n + 1}/{len(idx)} task={m['task']} seed={m['seed']} stage={m['stage']} "
              f"aims={[np.bincount(P[j]['aim'], minlength=len(nouns)).tolist() for j in P]} "
              f"{el:.0f}s elapsed, ~{el / (n + 1) * (len(idx) - n - 1) / 60:.0f} min left", flush=True)
    save(out, args, backend, meta, idx, rec_prompt, rec_pair, checks)


def save(out, args, backend, meta, idx, rec_prompt, rec_pair, checks):
    def stack(key, recs, pad_to=None):
        arrs = [np.asarray(r[key]) for r in recs]
        if pad_to is None:
            return np.stack(arrs)
        res = np.full((len(arrs),) + arrs[0].shape[:-1] + (pad_to,), np.nan, np.float32)
        for i, a in enumerate(arrs):
            res[i, ..., :a.shape[-1]] = a
        return res
    arrays = {k: stack(k, rec_prompt) for k in ("state", "noun", "n_obj", "is_target", "aim", "act10", "groups",
                                                 "noun_map", "img_txt", "probe", "n_text", "noun_len", "floor",
                                                 "ntok_counts", "int_aim", "int_delta")}
    arrays["act_obj"] = stack("act_obj", rec_prompt, 5)
    arrays["noun_obj"] = stack("noun_obj", rec_prompt, 5)
    if rec_pair:
        for k in ("state", "a", "b", "b_is_target", "same_len", "stats"):
            arrays[f"pair_{k}"] = stack(k, rec_pair)
    info = dict(config=backend.config_name, checkpoint=str(args.checkpoint), H=backend.H, k=args.k,
                states=[meta[i] for i in idx], groups=GROUPS, bands=BANDS,
                interventions=["mute noun", "noun x4", "noun x16", "mute text", "image extrap 2", "image extrap 4"],
                variants=["full", "text", "image"] + [f"img L{a}-{b - 1}" for a, b in BANDS] +
                         [f"all L{a}-{b - 1}" for a, b in BANDS],
                pair_stats=["sum dP.dB", "sum dB.dB", "n aims differ", "n follow B (of differ)", "n aim at B noun",
                            "full max diff"], checks=checks, rec=REC)
    np.savez_compressed(out / "raw.npz", info_json=json.dumps(info), **arrays)
    print(f"[noun_routing] wrote {out / 'raw.npz'}; checks {checks}", flush=True)
    print("===== noun_routing diagnose wrote", out, flush=True)


if __name__ == "__main__":
    import sys
    a = parse_args(sys.argv[1:])
    import os
    from openpi.training import config as _cfg
    name = os.environ.get("PI0_CONFIG") or ("pi05_libero" if "pi05" in Path(a.checkpoint).expanduser().resolve().name
                                            else "pi0_libero")
    mc = _cfg.get_config(name).model
    REC.update(n_text=mc.max_token_len, H=mc.action_horizon)
    main()
