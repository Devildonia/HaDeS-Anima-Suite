from nb_common import *

N06 = Enc("qwen_3_06b_base.safetensors", "STABLE_DIFFUSION")
BUDGET = 100
with torch.inference_mode():
    train = corpus(4000, 1)
    test = [p[1] for p in P] + corpus(60, 999)
    H = Enc("qwen3.5_9b_w4a8_hybrid.safetensors", "MOSS_IMAGE")
    ids, o = H.states(test[0], TAPS)
    print("CHK shapes", len(ids), tuple(o[1].shape), flush=True)
    i6, y, e6 = target(N06, test[0])
    print("CHK bytes agree", e6[-1] == H.ends(ids)[-1] == len(test[0]), "native cond", tuple(y.shape), len(i6))
    d = 4096 * len(TAPS) + 1
    A = torch.zeros(d, d, device=dev)
    B = torch.zeros(d, 1024, device=dev)
    first = []
    n = 0
    t0 = time.time()
    used = 0
    ax, ay = [], []
    for t in train:
        i6, y, e6 = target(N06, t)
        x = feats(H, t, e6)
        first.append(y[0])
        ax.append(x[1:])
        ay.append(y[1:])
        used += 1
        n += len(y) - 1
        if len(ax) == 32:
            X, Y = torch.cat(ax), torch.cat(ay)
            A += X.T @ X
            B += X.T @ Y
            ax, ay = [], []
        if time.time() - t0 > BUDGET:
            break
    print("CHK prompts", used, "tokens", n, round(time.time() - t0), "s", flush=True)
    te_ = [(t, *target(N06, t)) for t in test]
    fx = [feats(H, t, e) for t, _, _, e in te_]
    first = torch.stack(first).mean(0)
    torch.save([(t, x.cpu()) for (t, *_), x in zip(te_, fx)], S + "/nb/test_feats_hybrid.pt")
    del H
    mm.unload_all_models()
    torch.cuda.empty_cache()
    ybar = B[-1] / A[-1, -1]

    def score(W, rows, cols):
        num = den = 0.0
        cs = []
        for k in rows:
            y = te_[k][2][1:]
            p = fx[k][1:][:, cols] @ W
            num += float((p - y).pow(2).sum())
            den += float((y - ybar).pow(2).sum())
            cs.append(torch.cosine_similarity(p - ybar, y - ybar, dim=-1))
        return round(1 - num / den, 3), round(float(torch.cat(cs).mean()), 3)

    best = None
    for name, sel in [("tap%d" % TAPS[i], [i]) for i in range(len(TAPS))] + [("all", range(len(TAPS)))]:
        cols = torch.cat([torch.arange(i * 4096, (i + 1) * 4096) for i in sel] + [torch.tensor([d - 1])]).to(dev)
        a = A[cols][:, cols].double()
        b = B[cols].double()
        for lam in (1e-3, 1e-2, 1e-1):
            W = torch.linalg.solve(a + torch.eye(len(cols), device=dev, dtype=torch.float64) * lam * a.diagonal().mean(), b).float()
            v = score(W, range(8, 68), cols)
            q = score(W, range(8), cols)
            print("CHK", name, lam, "held-out synthetic R2/cos", v, "| 8 real prompts", q, flush=True)
            if best is None or v[0] > best[0]:
                best = (v[0], name, lam, W.cpu(), cols.cpu())
    torch.save(dict(W=best[3], cols=best[4], first=first.cpu(), ybar=ybar.cpu(), name=best[1], lam=best[2]), S + "/nb/translator.pt")
    print("CHK best", best[:3])
