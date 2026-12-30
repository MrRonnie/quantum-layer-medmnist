import copy, json, os, sys
import numpy as np, pandas as pd, torch
import run_experiments as f

DATA = ["breastmnist", "bloodmnist", "pneumoniamnist"]
MAIN, CNN = "results_main", "results_resnet18"

RATES = [1e-4, 3e-4, 1e-3, 3e-3]
_finetune, _load, now = f.finetune, f.load, {}


def load(name, a, dev, fs=0):
    now["name"], now["file"] = name, os.path.join(a.out, "chosen_rates.json")
    return _load(name, a, dev, fs)


def finetune(net, ms, tr, ytr, va, yva, a, dev, fs=0):
    chosen = json.load(open(now["file"])) if os.path.exists(now["file"]) else {}
    rates = [chosen[now["name"]]] if fs and now["name"] in chosen else RATES
    best = (-1, None, None)
    for lr in rates:
        print(f"    ResNet-18, fine-tuning rate {lr}", flush=True)
        m, b = copy.deepcopy(net), copy.copy(a)
        b.ft_lr, fc, names = lr, m.fc, m.named_parameters
        m.named_parameters = lambda *x, _n=names, **k: (
            ("head." + n[3:] if n.startswith("fc.") else n, p) for n, p in _n(*x, **k)
        )
        try:
            m = _finetune(m, ms, tr, ytr, va, yva, b, dev, fs)
        except ValueError:
            if len(rates) == 1:
                raise
            print("    this rate failed, skipping it", flush=True)
            continue
        with torch.no_grad():
            p = fc(torch.as_tensor(f.deep_features(m, ms, va, dev), device=dev)).softmax(-1).cpu().numpy()
        v = f.auc(yva, p)
        if v > best[0]:
            best = (v, lr, m)
    if len(rates) > 1:
        chosen[now["name"]] = best[1]
        json.dump(chosen, open(now["file"], "w"))
        print(f"    chosen rate for {now['name']}: {best[1]} (validation AUC {best[0]:.3f})", flush=True)
    return best[2]


def compare(data, nets=3):
    rows = []
    for name in data:
        for head in ("linear+quantum", "linear"):
            try:
                A = [np.load(os.path.join(MAIN, f"pred_{name}_net{i + 1}_100_{head}.npz")) for i in range(nets)]
                B = [np.load(os.path.join(CNN, f"pred_{name}_net{i + 1}_100_linear.npz")) for i in range(nets)]
            except FileNotFoundError as e:
                print("  not compared, file missing:", e.filename)
                continue
            y = B[0]["y_test"]
            assert all(np.array_equal(y, z["y_test"]) for z in A + B), "the two runs used different test images"
            a, b = np.concatenate([z["test"] for z in A]), np.concatenate([z["test"] for z in B])
            if len(a) != len(b):
                print(f"  {name}, {head}: not compared, the two runs used a different number of seeds")
                continue
            lo, hi = f.paired_ci(y, a, b, 2000 if a.shape[-1] == 2 else 200)
            au = [np.mean([f.auc(y, p) for p in q]) for q in (a, b)]
            ac = [(q.argmax(-1) == y).mean() for q in (a, b)]
            rows.append(
                dict(
                    data=name,
                    compare=f"ViT {head} - ResNet-18",
                    AUC_ours=au[0],
                    AUC_resnet18=au[1],
                    AUC_diff=au[0] - au[1],
                    CI_low=lo,
                    CI_high=hi,
                    clear=bool(lo > 0 or hi < 0),
                    ACC_ours=ac[0],
                    ACC_resnet18=ac[1],
                )
            )
    if rows:
        T = pd.DataFrame(rows).round(4)
        T.to_csv(os.path.join(CNN, "cnn_comparison.csv"), index=False)
        print("\n" + T.to_string(index=False) + f"\n\nSaved in {CNN}/cnn_comparison.csv")


if __name__ == "__main__":
    f.load, f.finetune = load, finetune
    sys.argv = [
        "run_experiments.py",
        "--finetune",
        "--backbone",
        "resnet18.a1_in1k",
        "--heads",
        "linear",
        "--out",
        "results_resnet18",
        "--data",
        *DATA,
    ] + sys.argv[1:]
    f.main()
    compare(DATA)
