"""
CNN Klasifikasi Citra Buah (Apple vs Orange) - implementasi NumPy murni
Metode peningkatan performa yang diadopsi: DATA AUGMENTATION
Evaluasi: Confusion Matrix + perhitungan MANUAL Accuracy, Precision, Recall, F1
(diverifikasi dengan scikit-learn).
"""
import os, sys, time, json, glob
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

SEED = 42
IMG = 64
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/fruit-dataset"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "out"
EPOCHS = 30
BATCH = 32
LR = 1e-3
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- DATA
def load_dataset():
    classes = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
    X, y = [], []
    for ci, c in enumerate(classes):
        for f in sorted(glob.glob(os.path.join(DATA_DIR, c, "*"))):
            im = Image.open(f).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
            X.append(np.asarray(im, dtype=np.float32) / 255.0)
            y.append(ci)
    X = np.stack(X).transpose(0, 3, 1, 2)  # N,C,H,W
    return X, np.array(y), classes

def stratified_split(y, rng, frac=(0.70, 0.15, 0.15)):
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx); a = int(frac[0] * n); b = int((frac[0] + frac[1]) * n)
        tr += list(idx[:a]); va += list(idx[a:b]); te += list(idx[b:])
    return np.array(tr, dtype=int), np.array(va, dtype=int), np.array(te, dtype=int)

def augment(xb, rng):
    """Data augmentation: flip horizontal, flip vertikal, geser (shift) acak, variasi brightness."""
    out = xb.copy()
    n = len(out)
    flip = rng.random(n) < 0.5
    out[flip] = out[flip][:, :, :, ::-1]
    flipv = rng.random(n) < 0.2
    out[flipv] = out[flipv][:, :, ::-1, :]
    for i in range(n):
        dx, dy = rng.integers(-6, 7, size=2)
        out[i] = np.roll(out[i], (dy, dx), axis=(1, 2))
    out *= rng.uniform(0.8, 1.2, size=(n, 1, 1, 1)).astype(np.float32)
    return np.clip(out, 0, 1)

# ---------------------------------------------------------------- LAYERS
class Conv:
    def __init__(self, cin, cout, rng, k=3):
        self.k = k
        self.W = (rng.standard_normal((cin * k * k, cout)) * np.sqrt(2.0 / (cin * k * k))).astype(np.float32)
        self.b = np.zeros(cout, np.float32)
    def forward(self, x):
        N, C, H, W = x.shape; k = self.k; p = k // 2
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        win = sliding_window_view(xp, (k, k), axis=(2, 3))          # N,C,H,W,k,k
        self.cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * H * W, C * k * k)
        self.shape = x.shape
        out = self.cols @ self.W + self.b
        return out.reshape(N, H, W, -1).transpose(0, 3, 1, 2)
    def backward(self, d):
        N, C, H, W = self.shape; k = self.k; p = k // 2
        d2 = d.transpose(0, 2, 3, 1).reshape(-1, d.shape[1])
        self.dW = self.cols.T @ d2
        self.db = d2.sum(0)
        dcols = (d2 @ self.W.T).reshape(N, H, W, C, k, k)
        dxp = np.zeros((N, C, H + 2 * p, W + 2 * p), np.float32)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + H, j:j + W] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, p:p + H, p:p + W]
    params = lambda self: [("W", self.W, "dW"), ("b", self.b, "db")]

class ReLU:
    def forward(self, x): self.m = x > 0; return x * self.m
    def backward(self, d): return d * self.m
    params = lambda self: []

class MaxPool:
    def forward(self, x):
        N, C, H, W = x.shape
        xr = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // 2, W // 2, 4)
        self.arg = xr.argmax(-1); self.shape = x.shape
        return xr.max(-1)
    def backward(self, d):
        N, C, H, W = self.shape
        g = np.zeros((N, C, H // 2, W // 2, 4), np.float32)
        np.put_along_axis(g, self.arg[..., None], d[..., None], -1)
        return g.reshape(N, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)
    params = lambda self: []

class Flatten:
    def forward(self, x): self.s = x.shape; return x.reshape(len(x), -1)
    def backward(self, d): return d.reshape(self.s)
    params = lambda self: []

class Dense:
    def __init__(self, i, o, rng):
        self.W = (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)
        self.b = np.zeros(o, np.float32)
    def forward(self, x): self.x = x; return x @ self.W + self.b
    def backward(self, d):
        self.dW = self.x.T @ d; self.db = d.sum(0); return d @ self.W.T
    params = lambda self: [("W", self.W, "dW"), ("b", self.b, "db")]

class Dropout:
    def __init__(self, p, rng): self.p = p; self.rng = rng; self.train = True
    def forward(self, x):
        if not self.train: return x
        self.m = (self.rng.random(x.shape) > self.p).astype(np.float32) / (1 - self.p)
        return x * self.m
    def backward(self, d): return d * self.m if self.train else d
    params = lambda self: []

class Adam:
    def __init__(self, layers, lr):
        self.lr = lr; self.t = 0
        self.items = [(l, n, g) for l in layers for (n, _, g) in l.params()]
        self.m = [np.zeros_like(getattr(l, n)) for l, n, g in self.items]
        self.v = [np.zeros_like(getattr(l, n)) for l, n, g in self.items]
    def step(self):
        self.t += 1
        for i, (l, n, g) in enumerate(self.items):
            gr = getattr(l, g); self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            mh = self.m[i] / (1 - 0.9 ** self.t); vh = self.v[i] / (1 - 0.999 ** self.t)
            getattr(l, n)[...] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def build(n_classes, rng):
    drop = Dropout(0.4, rng)
    layers = [Conv(3, 8, rng), ReLU(), MaxPool(),
              Conv(8, 16, rng), ReLU(), MaxPool(),
              Conv(16, 32, rng), ReLU(), MaxPool(),
              Flatten(), Dense(32 * (IMG // 8) ** 2, 64, rng), ReLU(), drop, Dense(64, n_classes, rng)]
    return layers, drop

def forward(layers, x):
    for l in layers: x = l.forward(x)
    return x

def predict(layers, drop, X, bs=128):
    drop.train = False
    out = np.concatenate([softmax(forward(layers, X[i:i + bs])) for i in range(0, len(X), bs)])
    drop.train = True
    return out

def train(Xtr, ytr, Xva, yva, n_classes, use_aug, seed):
    rng = np.random.default_rng(seed)
    layers, drop = build(n_classes, rng)
    opt = Adam(layers, LR)
    hist = dict(loss=[], acc=[], val_loss=[], val_acc=[])
    for ep in range(EPOCHS):
        perm = rng.permutation(len(Xtr)); tl, tc = 0.0, 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = augment(Xtr[idx], rng) if use_aug else Xtr[idx]
            yb = ytr[idx]
            p = softmax(forward(layers, xb))
            tl += -np.log(p[np.arange(len(yb)), yb] + 1e-9).sum(); tc += (p.argmax(1) == yb).sum()
            d = p.copy(); d[np.arange(len(yb)), yb] -= 1; d /= len(yb)
            for l in reversed(layers): d = l.backward(d)
            opt.step()
        pv = predict(layers, drop, Xva)
        vl = -np.log(pv[np.arange(len(yva)), yva] + 1e-9).mean()
        hist["loss"].append(float(tl / len(Xtr))); hist["acc"].append(float(tc / len(Xtr)))
        hist["val_loss"].append(float(vl)); hist["val_acc"].append(float((pv.argmax(1) == yva).mean()))
        print(f"  [{'AUG' if use_aug else 'BASE'}] epoch {ep+1:02d}/{EPOCHS} loss={hist['loss'][-1]:.4f} "
              f"acc={hist['acc'][-1]:.4f} val_loss={vl:.4f} val_acc={hist['val_acc'][-1]:.4f}", flush=True)
    return layers, drop, hist

# ---------------------------------------------------------------- EVALUASI MANUAL
def confusion_matrix_manual(y_true, y_pred, n):
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred): cm[t, p] += 1
    return cm

def metrics_manual(cm):
    """Baris = aktual, kolom = prediksi. TP, FP, FN, TN dihitung dari confusion matrix."""
    n = cm.shape[0]; total = cm.sum(); res = {}
    for c in range(n):
        TP = cm[c, c]; FP = cm[:, c].sum() - TP; FN = cm[c, :].sum() - TP; TN = total - TP - FP - FN
        prec = TP / (TP + FP) if TP + FP else 0.0
        rec = TP / (TP + FN) if TP + FN else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        res[c] = dict(TP=int(TP), FP=int(FP), FN=int(FN), TN=int(TN), precision=prec, recall=rec,
                      f1=f1, specificity=TN / (TN + FP) if TN + FP else 0.0)
    acc = np.trace(cm) / total
    return acc, res

if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    X, y, classes = load_dataset()
    print("Dataset:", X.shape, dict(zip(classes, np.bincount(y))))
    tr, va, te = stratified_split(y, rng)
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    print(f"Split: train={len(tr)} val={len(va)} test={len(te)}")

    results = {}
    for name, aug in [("baseline", False), ("augmentasi", True)]:
        print(f"\n=== Training model {name} ===")
        layers, drop, hist = train(Xtr, ytr, Xva, yva, len(classes), aug, SEED)
        pt = predict(layers, drop, Xte); yp = pt.argmax(1)
        cm = confusion_matrix_manual(yte, yp, len(classes))
        acc, per = metrics_manual(cm)
        results[name] = dict(hist=hist, cm=cm.tolist(), acc=float(acc), per=per,
                             y_pred=yp.tolist(), prob=pt.tolist())
        print(f"Test accuracy {name}: {acc:.4f}\n{cm}")

    results["meta"] = dict(classes=classes, n_train=len(tr), n_val=len(va), n_test=len(te),
                           te_idx=te.tolist(), y_test=yte.tolist(), seconds=time.time() - t0)
    json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), default=float)
    np.savez_compressed(os.path.join(OUT_DIR, "test_images.npz"), X=Xte, y=yte)
    print("Selesai dalam %.1f detik" % (time.time() - t0))
