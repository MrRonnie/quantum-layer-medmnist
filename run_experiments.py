import argparse, math, os, time, warnings
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

NQ, NL = 8, 3
HEADS = [
    "linear+quantum",
    "linear+no_entangle",
    "linear+cosine",
    "linear+tanh",
    "quantum",
    "no_entangle",
    "cosine",
    "tanh",
    "linear",
    "old_fixed",
]


def ring_perm(n, dev):
    idx = torch.arange(2**n, device=dev)
    for q in range(n):
        c, t = n - 1 - q, n - 1 - (q + 1) % n
        idx = idx ^ (((idx >> c) & 1) << t)
    return torch.argsort(idx)


def all_qubits(g):
    for d in (2, 4):
        g = torch.einsum("sbqij,sbqkl->sbqikjl", g[:, :, 0::2], g[:, :, 1::2]).flatten(-4, -3).flatten(-2, -1)
    return g


def circuit(x, th, entangle=True):
    S, B, n = x.shape
    c, s = torch.cos(x / 2), torch.sin(x / 2)
    ry = torch.stack((c, -s, s, c), -1).reshape(S, B, n, 2, 2).to(torch.complex64)
    a, b, w = th.unbind(-1)
    C, D = torch.cos(b / 2), torch.sin(b / 2)
    e = lambda t: torch.polar(torch.ones_like(t), t)
    rot = torch.stack((e(-(a + w) / 2) * C, -e((a - w) / 2) * D, e((w - a) / 2) * D, e((a + w) / 2) * C), -1)
    rot = rot.reshape(*a.shape, 2, 2)
    perm = ring_perm(n, x.device)
    k = all_qubits(ry)
    psi = (k[:, :, 0, :, :1] @ k[:, :, 1, :, :1].transpose(-1, -2)).flatten(2)
    L = th.shape[1]
    for l in range(L):
        if entangle:
            psi = psi[..., perm]
        r = rot[:, l][:, None]
        k = all_qubits(ry @ r if l < L - 1 else r)
        psi = (k[:, :, 0] @ psi.reshape(S, B, 16, 16) @ k[:, :, 1].transpose(-1, -2)).flatten(2)
    p = psi.real**2 + psi.imag**2
    bits = (torch.arange(2**n, device=x.device)[:, None] >> torch.arange(n - 1, -1, -1, device=x.device)) & 1
    return p @ (1 - 2 * bits).to(p.dtype)


def old_fixed_features(img):
    im = F.interpolate(img[:, None], size=(14, 14), mode="bilinear", antialias=True, align_corners=False)
    c = torch.cos(math.pi * F.unfold(im, 3, stride=2).transpose(1, 2))
    f = torch.cumprod(c, -1)
    f0 = torch.prod(c[..., 1:], -1)
    return torch.cat((f0[..., None], f[..., 1:]), -1).flatten(1)


class Heads(torch.nn.Module):
    def __init__(self, kind, S, d, C, dev):
        super().__init__()
        self.plus = kind.startswith("linear+")
        self.kind = kind = kind.replace("linear+", "")
        g = [torch.Generator().manual_seed(1000 + s) for s in range(S)]
        rnd = lambda *sh, sc=1.0: torch.nn.Parameter(
            torch.stack([sc * torch.randn(*sh, generator=k) for k in g]).to(dev)
        )
        if kind in ("linear", "old_fixed"):
            self.W, self.b = rnd(d, C, sc=0.01), rnd(1, C, sc=0.0)
            return
        self.P, self.p = rnd(d, NQ, sc=d**-0.5), rnd(1, NQ, sc=0.0)
        self.W, self.b = rnd(NQ, C, sc=NQ**-0.5), rnd(1, C, sc=0.0)
        if self.plus:
            self.R = rnd(d, C, sc=0.01)
        if kind in ("quantum", "no_entangle"):
            self.th = rnd(NL, NQ, 3, sc=0.3)
        else:
            self.M, self.m = rnd(NQ, NQ, sc=NQ**-0.5), rnd(1, NQ, sc=0.3)

    def forward(self, x, drop=0.0):
        x = F.dropout(x, drop, self.training)
        skip = x @ self.R if self.plus else 0
        if hasattr(self, "P"):
            a = math.pi / 2 * torch.tanh(x @ self.P + self.p)
            if self.kind in ("quantum", "no_entangle"):
                x = circuit(a, self.th, self.kind == "quantum")
            else:
                x = (torch.cos if self.kind == "cosine" else torch.tanh)(a @ self.M + self.m)
        return x @ self.W + self.b + skip


def auc(y, p):
    return roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr", average="macro")


@torch.no_grad()
def predict(model, X, S, bs=1024):
    model.eval()
    return torch.cat([model(x.expand(S, -1, -1)).softmax(-1) for x in X.split(bs)], 1).cpu().numpy()


def train(kind, D, frac, a, dev, lr):
    S, C, y = a.seeds, D["C"], D["y_train"]
    key = "old" if kind == "old_fixed" else "feat"
    Xtr, Xva, Xte = [
        torch.as_tensor(D[f"{key}_{s}"], dtype=torch.float32, device=dev) for s in ("train", "val", "test")
    ]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = [(t - mu) / sd for t in (Xtr, Xva, Xte)]
    Y = torch.as_tensor(y, device=dev)
    pick = []
    for s in range(S):
        r = np.random.default_rng(s)
        pick.append(
            np.concatenate(
                [r.permutation(np.flatnonzero(y == c))[: max(2, round(frac * (y == c).sum()))] for c in range(C)]
            )
        )
    pick = torch.as_tensor(np.stack(pick), device=dev)
    m = pick.shape[1]
    bs = a.batch or (32 if len(y) < 1000 else 128)
    torch.manual_seed(0)
    model = Heads(kind, S, Xtr.shape[1], C, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    best, state = np.full(S, -1.0), {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(a.epochs or (50 if len(y) < 1000 else 20)):
        model.train()
        order = pick.gather(1, torch.rand(S, m, device=dev).argsort(1))
        for i in range(0, m, bs):
            j = order[:, i : i + bs]
            out = model(Xtr[j], a.dropout)
            loss = F.cross_entropy(out.reshape(-1, C), Y[j].reshape(-1)) * S
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        pv = predict(model, Xva, S)
        for s in range(S):
            v = auc(D["y_val"], pv[s])
            if v > best[s]:
                best[s] = v
                for k, t in model.state_dict().items():
                    state[k][s] = t[s].detach().clone()
    model.load_state_dict(state)
    return predict(model, Xva, S), predict(model, Xte, S), best.mean()


def near_copies(tr, te, thr):
    f = lambda t: F.normalize(
        (v := F.interpolate(t[:, None], size=(32, 32), mode="area").flatten(1)) - v.mean(1, keepdim=True), dim=1
    )
    a, b = f(tr), f(te)
    return torch.cat([(x @ b.T).max(1).values > thr for x in a.split(1024)]).cpu().numpy()


def backbone(name, dev, classes=0):
    try:
        import timm

        net = timm.create_model(name, pretrained=True, num_classes=classes)
        c = net.pretrained_cfg
        mu, sd = c["mean"], c["std"]
    except Exception as e:
        if "dino" not in name or classes:
            raise
        print("  timm weights not available, trying the official DINO download:", type(e).__name__)
        net = torch.hub.load("facebookresearch/dino:main", "dino_vitb16")
        mu, sd = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return net.to(dev), [torch.tensor(v, device=dev)[None, :, None, None] for v in (mu, sd)]


def to_input(imgs, ms, dev):
    x = torch.as_tensor(imgs, device=dev).float() / 255
    x = x.permute(0, 3, 1, 2) if x.ndim == 4 else x[:, None].repeat(1, 3, 1, 1)
    return (x - ms[0]) / ms[1]


def finetune(net, ms, tr, ytr, va, yva, a, dev, fs=0):
    amp = lambda: torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    groups = [
        {"params": [p for n, p in net.named_parameters() if not n.startswith("head")], "lr": a.ft_lr},
        {"params": [p for n, p in net.named_parameters() if n.startswith("head")], "lr": a.ft_lr * 20},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    E = a.ft_epochs or (15 if len(tr) < 1000 else 5)
    steps = E * math.ceil(len(tr) / a.ft_batch)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / (0.1 * steps + 1), 0.5 * (1 + math.cos(math.pi * i / steps)))
    )
    r, best, state = np.random.default_rng(fs), -1, None
    for ep in range(E):
        net.train()
        o = r.permutation(len(tr))
        for i in range(0, len(o), a.ft_batch):
            j = o[i : i + a.ft_batch]
            x = to_input(tr[j], ms, dev)
            if r.random() < 0.5:
                x = x.flip(-1)
            x = torch.roll(x, tuple(int(v) for v in r.integers(-12, 13, 2)), (-2, -1))
            with amp():
                loss = F.cross_entropy(net(x), torch.as_tensor(ytr[j], device=dev), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sch.step()
        net.eval()
        with torch.no_grad():
            p = []
            for i in range(0, len(va), 32):
                with amp():
                    q = net(to_input(va[i : i + 32], ms, dev))
                p.append(q.float().softmax(-1).cpu().numpy())
        v = auc(yva, np.concatenate(p))
        print(f"    network {fs + 1}, fine-tuning epoch {ep + 1}/{E}: validation AUC {v:.3f}", flush=True)
        if v > best:
            best, state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.reset_classifier(0)
    return net


@torch.no_grad()
def deep_features(net, ms, imgs, dev):
    net.eval()
    return torch.cat([net(to_input(imgs[i : i + 32], ms, dev)).float().cpu() for i in range(0, len(imgs), 32)]).numpy()


def load(name, a, dev, fs=0):
    if name == "demo":
        from sklearn.datasets import load_digits

        X, y = load_digits(return_X_y=True)
        y, im = (y == 8).astype(int), torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 8, 8)
        o = np.random.default_rng(0).permutation(len(y))
        cut = dict(train=o[:546], val=o[546:624], test=o[624:780])
        D = {"C": 2}
        for s, i in cut.items():
            D[f"y_{s}"], D[f"feat_{s}"], D[f"old_{s}"] = y[i], X[i], old_fixed_features(im[i]).numpy()
        return D
    path = os.path.join(
        a.out, f"features_{name}_{a.backbone}{'_finetuned' + (str(fs + 1) if fs else '') if a.finetune else ''}.npz"
    )
    if not os.path.exists(path):
        if name == "dermamnist_c":
            f = os.path.join(a.out, "dermamnist_corrected_224.npz")
            if not os.path.exists(f):
                torch.hub.download_url_to_file(
                    "https://zenodo.org/records/12739457/files/dermamnist_corrected_224.npz", f
                )
            raw = np.load(f)
            get = lambda s: (raw[f"{s}_images"], raw[f"{s}_labels"])
        else:
            import medmnist

            cls = getattr(medmnist, medmnist.INFO[name]["python_class"])
            get = lambda s: (lambda d: (d.imgs, d.labels))(cls(split=s, download=True, size=224))
        Z, G, I = {}, {}, {}
        for s in ("train", "val", "test"):
            I[s], y = get(s)
            y = y.reshape(-1).astype(int)
            Z[f"y_{s}"] = 1 - y if name == "breastmnist" else y
            g = torch.as_tensor(I[s][:, ::2, ::2]).float() / 255
            G[s] = g.mean(-1) if g.ndim == 4 else g
            Z[f"old_{s}"] = old_fixed_features(G[s]).numpy()
            print(f"  {name} {s}: {len(y)} images", flush=True)
        for s in ("train", "val"):
            Z[f"copy_{s}"] = near_copies(G[s], G["test"], a.copy_thr)
        torch.manual_seed(fs)
        net, ms = backbone(a.backbone, dev, int(Z["y_train"].max()) + 1 if a.finetune else 0)
        if a.finetune:
            k, v = ~Z["copy_train"], ~Z["copy_val"]
            net = finetune(net, ms, I["train"][k], Z["y_train"][k], I["val"][v], Z["y_val"][v], a, dev, fs)
        for s in I:
            print(f"  {name} {s}: computing features once ...", flush=True)
            Z[f"feat_{s}"] = deep_features(net, ms, I[s], dev)
        np.savez(path, **Z)
    Z = dict(np.load(path))
    for s in ("train", "val"):
        k = ~Z[f"copy_{s}"]
        print(f"  {name}: removed {int((~k).sum())} of {len(k)} {s} images that are near-copies of a test image")
        for q in ("y", "feat", "old"):
            Z[f"{q}_{s}"] = Z[f"{q}_{s}"][k]
    Z["C"] = int(Z["y_train"].max()) + 1
    return Z


def score(D, pv, pt):
    r = dict(AUC=auc(D["y_test"], pt), ACC=float((pt.argmax(1) == D["y_test"]).mean()))
    if D["C"] == 2:
        yv, v = D["y_val"], pv[:, 1]
        cand = np.unique(v)
        t = cand[np.argmax([(v[yv == 1] >= c).mean() + (v[yv == 0] < c).mean() for c in cand])]
        h = pt[:, 1] >= t
        r.update(Sensitivity=float(h[D["y_test"] == 1].mean()), Specificity=float((~h[D["y_test"] == 0]).mean()))
    return r


def paired_ci(y, A, B, n=2000):
    r, d = np.random.default_rng(0), []
    while len(d) < n:
        i = r.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)):
            d.append(np.mean([auc(y[i], a[i]) - auc(y[i], b[i]) for a, b in zip(A, B)]))
    return np.percentile(d, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["breastmnist", "pneumoniamnist", "dermamnist_c"])
    p.add_argument("--heads", nargs="+", default=HEADS, choices=HEADS)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=0, help="0 = 50 for small sets, 20 for large")
    p.add_argument("--batch", type=int, default=0, help="0 = 32 for small sets, 128 for large")
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 3e-3, 1e-2])
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--backbone", default=None)
    p.add_argument("--copy_thr", type=float, default=0.99)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", default=None)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--finetune", action="store_true")
    p.add_argument("--ft_epochs", type=int, default=0, help="0 = 15 for small sets, 5 for large")
    p.add_argument("--ft_seeds", type=int, default=3)
    p.add_argument("--ft_lr", type=float, default=2e-5)
    p.add_argument("--ft_batch", type=int, default=16)
    a = p.parse_args()
    a.backbone = a.backbone or (
        "vit_base_patch16_224.augreg2_in21k_ft_in1k" if a.finetune else "vit_base_patch16_224.dino"
    )
    if a.finetune:
        a.fractions = [1.0]
    a.out = a.out or ("results_demo" if a.demo else "results_main" if a.finetune else "results_frozen")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.demo:
        a.data, a.seeds, a.epochs, a.boot, a.fractions = ["demo"], 3, 30, 200, [0.25, 1.0]
        print("DEMO: small digit pictures, NOT medical data. These numbers mean nothing for the paper.")
    os.makedirs(a.out, exist_ok=True)
    print("Running on", dev)
    rows, diffs, t0 = [], [], time.time()
    MAIN = "linear+quantum" if "linear+quantum" in a.heads else "quantum"
    for name in a.data:
        LR, P = {}, {}
        for fs in range(a.ft_seeds if a.finetune else 1):
            D = load(name, a, dev, fs)
            if fs == 0:
                for h in a.heads:
                    t = time.time()
                    v = [train(h, D, 1.0, a, dev, lr)[2] for lr in a.lrs] if len(a.lrs) > 1 else [0]
                    LR[h] = a.lrs[int(np.argmax(v))]
                    print(f"  {name}: learning rate for {h} = {LR[h]}  ({time.time() - t:.0f}s)", flush=True)
            for fr in a.fractions:
                for h in a.heads:
                    t = time.time()
                    pv, pt, best = train(h, D, fr, a, dev, LR[h])
                    P.setdefault((fr, h), []).append(pt)
                    np.savez(
                        os.path.join(a.out, f"pred_{name}_net{fs + 1}_{int(fr * 100)}_{h}.npz"),
                        val=pv,
                        test=pt,
                        y_val=D["y_val"],
                        y_test=D["y_test"],
                    )
                    S = [score(D, pv[s], pt[s]) for s in range(a.seeds)]
                    rows += [
                        dict(
                            data=name,
                            fraction=fr,
                            head=h,
                            network=fs + 1,
                            seed=s,
                            lr=LR[h],
                            val_AUC=auc(D["y_val"], pv[s]),
                            **r,
                        )
                        for s, r in enumerate(S)
                    ]
                    print(
                        f"{name:15s} net {fs + 1} {int(fr * 100):3d}%  {h:19s} AUC {np.mean([r['AUC'] for r in S]):.3f}  ACC {np.mean([r['ACC'] for r in S]):.3f}  ({time.time() - t:.0f}s)",
                        flush=True,
                    )
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "all_seeds.csv"), index=False)
        for fr in a.fractions:
            for h in a.heads:
                if h != MAIN and (fr, MAIN) in P:
                    A, B = np.concatenate(P[fr, MAIN]), np.concatenate(P[fr, h])
                    lo, hi = paired_ci(D["y_test"], A, B, a.boot if D["C"] == 2 else min(a.boot, 200))
                    d = np.mean([auc(D["y_test"], x) - auc(D["y_test"], z) for x, z in zip(A, B)])
                    diffs.append(
                        dict(
                            data=name,
                            fraction=fr,
                            compare=f"{MAIN} - {h}",
                            AUC_diff=d,
                            CI_low=lo,
                            CI_high=hi,
                            clear=bool(lo > 0 or hi < 0),
                        )
                    )
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "all_seeds.csv"), index=False)
    M = (
        R.drop(columns=["seed", "lr", "network"])
        .groupby(["data", "fraction", "head"], sort=False)
        .agg(["mean", "std"])
        .round(3)
    )
    M.columns = ["_".join(c) for c in M.columns]
    M.to_csv(os.path.join(a.out, "summary.csv"))
    print("\nAverage over all networks and seeds\n" + M[["AUC_mean", "AUC_std", "ACC_mean", "ACC_std"]].to_string())
    pd.DataFrame(diffs).round(4).to_csv(os.path.join(a.out, "quantum_vs_others.csv"), index=False)
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Tables are in the folder '{a.out}'.")


if __name__ == "__main__":
    main()
