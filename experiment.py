"""Cross-entropy evaluation of maritime target classifiers (NumPy implementation)."""
import csv, json, math, os
import numpy as np
from PIL import Image

RNG = np.random.default_rng(20261128)
CLASSES = ['ship', 'buoy', 'float']
C2I = {c: i for i, c in enumerate(CLASSES)}
os.makedirs('results', exist_ok=True)

# ---------------------------------------------------------------- data
rows = [r for r in csv.DictReader(open('data/dataset.csv', encoding='utf-8')) if os.path.exists(os.path.join('data/crops', r['file']))]
print('samples', len(rows))

def hog(gray):
    g = np.asarray(gray, dtype=np.float32) / 255.0
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8.0
    bins = np.minimum(ang.astype(np.int32), 7)
    cell = 16  # 64x64 -> 4x4 cells
    out = np.zeros((4, 4, 8), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            m = mag[i*cell:(i+1)*cell, j*cell:(j+1)*cell]
            b = bins[i*cell:(i+1)*cell, j*cell:(j+1)*cell]
            out[i, j] = np.bincount(b.ravel(), weights=m.ravel(), minlength=8)
    out = out / (np.linalg.norm(out) + 1e-6)
    return out.ravel()

def features(path, row):
    im = Image.open(path).convert('RGB')
    small = np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = im.convert('L')
    h = hog(gray.resize((64, 64), Image.Resampling.BILINEAR))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    means = arr.mean(axis=(0, 1)); stds = arr.std(axis=(0, 1))
    hist = []
    for c in range(3):
        hh, _ = np.histogram(arr[:, :, c], bins=8, range=(0, 1), density=False)
        hist.append(hh / hh.sum())
    g = np.asarray(gray, dtype=np.float32) / 255.0
    gx = np.abs(np.diff(g, axis=1)).mean(); gy = np.abs(np.diff(g, axis=0)).mean()
    ent = -np.sum((np.bincount((g * 255).astype(np.uint8).ravel(), minlength=256) / g.size) *
                  np.log2(np.bincount((g * 255).astype(np.uint8).ravel(), minlength=256) / g.size + 1e-12))
    extra = np.array([*means, *stds, *np.concatenate(hist), gx, gy, ent,
                      float(row['box_w']) / (float(row['box_h']) + 1e-6),
                      math.log(float(row['box_w']) * float(row['box_h']) + 1e-6)], dtype=np.float32)
    return np.concatenate([small.ravel(), h, extra])

X, y, split, meta = [], [], [], []
if os.path.exists('results/features.npz'):
    d = np.load('results/features.npz', allow_pickle=True)
    X, y, split = d['X'], d['y'], d['split']
    meta = rows
    print('loaded feature cache', X.shape)
else:
    for r in rows:
        p = os.path.join('data/crops', r['file'])
        X.append(features(p, r)); y.append(C2I[r['label']]); split.append(r['split']); meta.append(r)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y); split = np.asarray(split)
    print('raw features', X.shape)
    np.savez_compressed('results/features.npz', X=X, y=y, split=split, files=np.array([r['file'] for r in rows]))

tr = np.where(split == 'train')[0]; va = np.where(split == 'val')[0]; te = np.where(split == 'test')[0]

# augmentation: horizontal flips + mild brightness jitter
def aug_features(idx):
    out = [X[idx]]
    for r in [rows[i] for i in idx]:
        im = Image.open(os.path.join('data/crops', r['file'])).convert('RGB')
        out.append(features_from_image(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), r))
        arr = np.asarray(im, dtype=np.float32)
        for f in (0.9, 1.1):
            out.append(features_from_image(Image.fromarray(np.clip(arr * f, 0, 255).astype(np.uint8)), r))
    return np.vstack(out)

def features_from_image(im, row):
    small = np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = im.convert('L')
    h = hog(gray.resize((64, 64), Image.Resampling.BILINEAR))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    means = arr.mean(axis=(0, 1)); stds = arr.std(axis=(0, 1))
    hist = []
    for c in range(3):
        hh, _ = np.histogram(arr[:, :, c], bins=8, range=(0, 1))
        hist.append(hh / hh.sum())
    g = np.asarray(gray, dtype=np.float32) / 255.0
    gx = np.abs(np.diff(g, axis=1)).mean(); gy = np.abs(np.diff(g, axis=0)).mean()
    histg = np.bincount((g * 255).astype(np.uint8).ravel(), minlength=256) / g.size
    ent = -np.sum(histg * np.log2(histg + 1e-12))
    extra = np.array([*means, *stds, *np.concatenate(hist), gx, gy, ent,
                      float(row['box_w']) / (float(row['box_h']) + 1e-6),
                      math.log(float(row['box_w']) * float(row['box_h']) + 1e-6)], dtype=np.float32)
    return np.concatenate([small.ravel(), h, extra])

Xtr_aug = aug_features(tr)
ytr_aug = np.tile(y[tr], 4)
print('augmented train', Xtr_aug.shape)

# standardize + PCA fitted on augmented training data
mu = Xtr_aug.mean(axis=0); sd = Xtr_aug.std(axis=0) + 1e-6
Zall = (Xtr_aug - mu) / sd
mean_z = Zall.mean(axis=0)
# subsample for SVD fit
U, S, Vt = np.linalg.svd(Zall[::2] - mean_z, full_matrices=False)
K = 100
Wp = Vt[:K].T
Ztr = (Zall - mean_z) @ Wp
Zva = ((X[va] - mu) / sd - mean_z) @ Wp
Zte = ((X[te] - mu) / sd - mean_z) @ Wp
zmu = Ztr.mean(axis=0); zsd = Ztr.std(axis=0) + 1e-6
Ztr = (Ztr - zmu) / zsd; Zva = (Zva - zmu) / zsd; Zte = (Zte - zmu) / zsd
print('PCA', Ztr.shape, 'explained', S[:K].sum() / S.sum())

def onehot(yy, n=3):
    return np.eye(n)[yy]

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def ce_loss(p, yy):
    return float(-np.mean(np.log(p[np.arange(len(yy)), yy] + 1e-12)))

def accuracy(p, yy):
    return float(np.mean(p.argmax(axis=1) == yy))

def train_softmax(Xtr, ytr, Xva, yva, epochs=900, lr=0.01, l2=3e-3):
    n, d = Xtr.shape
    W = np.zeros((d, 3)); b = np.zeros(3)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    hist = []; best = (1e9, None, None, -1)
    for ep in range(1, epochs + 1):
        p = softmax(Xtr @ W + b)
        Y = onehot(ytr)
        g = (p - Y) / n
        gW = Xtr.T @ g + l2 * W; gb = g.sum(axis=0)
        for par, grad, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad ** 2
            par -= lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
        if ep % 5 == 0 or ep == 1:
            pv = softmax(Xva @ W + b)
            hist.append(dict(epoch=ep, train_ce=ce_loss(p, ytr), val_ce=ce_loss(pv, yva),
                             train_acc=accuracy(p, ytr), val_acc=accuracy(pv, yva)))
            if ce_loss(pv, yva) < best[0]:
                best = (ce_loss(pv, yva), W.copy(), b.copy(), ep)
    return best[1], best[2], hist, best[3]

def train_mlp(Xtr, ytr, Xva, yva, epochs=1200, lr=0.004, l2=2e-4, hidden=64, pdrop=0.25, seed=1):
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    W1 = rng.normal(0, math.sqrt(2 / d), (d, hidden)).astype(np.float64); b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 3)).astype(np.float64); b2 = np.zeros(3)
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    hist = []; best = (1e9, None, -1)
    for ep in range(1, epochs + 1):
        mask = (rng.random((n, hidden)) > pdrop) / (1 - pdrop)
        a1 = np.maximum(Xtr @ W1 + b1, 0) * mask
        p = softmax(a1 @ W2 + b2)
        Y = onehot(ytr)
        g2 = (p - Y) / n
        gW2 = a1.T @ g2 + l2 * W2; gb2 = g2.sum(axis=0)
        da = (g2 @ W2.T) * mask * (Xtr @ W1 + b1 > 0)
        gW1 = Xtr.T @ da + l2 * W1; gb1 = da.sum(axis=0)
        for par, grad, m, v in zip(params, [gW1, gb1, gW2, gb2], ms, vs):
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad ** 2
            par -= lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
        if ep % 5 == 0 or ep == 1:
            pv = softmax(np.maximum(Xva @ W1 + b1, 0) @ W2 + b2)
            hist.append(dict(epoch=ep, train_ce=ce_loss(p, ytr), val_ce=ce_loss(pv, yva),
                             train_acc=accuracy(p, ytr), val_acc=accuracy(pv, yva)))
            if ce_loss(pv, yva) < best[0]:
                best = (ce_loss(pv, yva), (W1.copy(), b1.copy(), W2.copy(), b2.copy()), ep)
    return best[1], hist, best[2]

def predict_mlp(params, X):
    W1, b1, W2, b2 = params
    return softmax(np.maximum(X @ W1 + b1, 0) @ W2 + b2)

print('train softmax')
Zlr = Ztr[::4, :60]; ylr = ytr_aug[::4]
Zlr_va = Zva[:, :60]
W, b, hist_lr, ep_lr = train_softmax(Zlr, ylr, Zlr_va, y[va], epochs=1200, lr=0.01, l2=0.03)
print('best epoch', ep_lr)
print('train mlp ensemble')
mlp_params = []
for seed in range(1, 6):
    params, hist, ep = train_mlp(Ztr, ytr_aug, Zva, y[va], seed=seed)
    mlp_params.append(params)
    print('seed', seed, 'best epoch', ep, 'val ce', min(r['val_ce'] for r in hist))
    if seed == 1:
        hist_mlp = hist; ep_mlp = ep
Plr = softmax(Zte[:, :60] @ W + b)
Pmlp_te = predict_mlp(mlp_params[0], Zte)
Pens = np.mean([predict_mlp(p, Zte) for p in mlp_params], axis=0)

# temperature scaling of the deep ensemble on validation
Pens_va = np.mean([predict_mlp(p, Zva) for p in mlp_params], axis=0)
logits_va = np.log(Pens_va + 1e-12)
def nll_T(T):
    return ce_loss(softmax(logits_va / T), y[va])
lo, hi = 0.2, 5.0
for _ in range(80):
    m1 = lo + (hi - lo) / 3; m2 = hi - (hi - lo) / 3
    if nll_T(m1) < nll_T(m2): hi = m2
    else: lo = m1
T = (lo + hi) / 2
Pens_T = softmax(np.log(Pens + 1e-12) / T)
print('temperature', T, 'val nll before/after', nll_T(1), nll_T(T))

prior = np.bincount(y[tr], minlength=3) / len(tr)
Pprior = np.tile(prior, (len(te), 1))
models = {'Prior': Pprior, 'Softmax': Plr, 'MLP': Pmlp_te, 'Ensemble': Pens, 'Ensemble+T': Pens_T}
np.savez_compressed('results/probs.npz', y=y[te], Prior=Pprior, Softmax=Plr, MLP=Pmlp_te,
                    Ensemble=Pens, EnsembleT=Pens_T)

def ece(p, yy, bins=15):
    conf = p.max(axis=1); pred = p.argmax(axis=1); corr = (pred == yy).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0; rel = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i+1]) if i else (conf >= 0) & (conf <= edges[0])
        if m.sum() > 0:
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
            rel.append(dict(lo=float(edges[i]), hi=float(edges[i+1]), n=int(m.sum()),
                            conf=float(conf[m].mean()), acc=float(corr[m].mean())))
    return float(e), rel

def brier(p, yy):
    Y = onehot(yy)
    return float(np.mean(np.sum((p - Y) ** 2, axis=1)))

def auc_score(score, label):
    # Mann-Whitney AUC, label=1 means error
    pos = score[label == 1]; neg = score[label == 0]
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    allv = np.concatenate([pos, neg]); order = allv.argsort()
    ranks = np.empty_like(order, dtype=float); ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    from collections import defaultdict
    d = defaultdict(list)
    for v, r in zip(allv, ranks): d[v].append(r)
    for v, rs in d.items():
        if len(rs) > 1: ranks[np.isin(allv, v)] = np.mean(rs)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def boot_ci(p, yy, metric, B=3000):
    vals = []
    n = len(yy)
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        vals.append(metric(p[idx], yy[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

summary = {}
per_class = []
for name, p in models.items():
    yy = y[te]
    ce = ce_loss(p, yy); acc = accuracy(p, yy)
    e, rel = ece(p, yy)
    correct = p.argmax(axis=1) == yy
    summary[name] = dict(ce=ce, perplexity=float(math.exp(ce)), acc=acc, brier=brier(p, yy),
                         ece=e, mean_conf=float(p.max(axis=1).mean()),
                         ce_correct=float(-np.mean(np.log(p[np.arange(len(yy)), yy][correct] + 1e-12))) if correct.any() else None,
                         ce_wrong=float(-np.mean(np.log(p[np.arange(len(yy)), yy][~correct] + 1e-12))) if (~correct).any() else None,
                         acc_ci=boot_ci(p, yy, accuracy), ce_ci=boot_ci(p, yy, ce_loss),
                         error_auc=auc_score(-np.log(p[np.arange(len(yy)), yy] + 1e-12), (~correct).astype(int)),
                         conf=rel)
    for k, cname in enumerate(CLASSES):
        m = yy == k
        summary[name][f'acc_{cname}'] = float(np.mean(p[m].argmax(axis=1) == yy[m]))
        summary[name][f'ce_{cname}'] = ce_loss(p[m], yy[m])
        per_class.append(dict(model=name, cls=cname, n=int(m.sum()),
                              acc=float(np.mean(p[m].argmax(axis=1) == yy[m])),
                              ce=ce_loss(p[m], yy[m])))
    print(name, summary[name])

# confusion matrices
conf = {}
for name, p in models.items():
    cm = np.zeros((3, 3), dtype=int)
    for t, q in zip(y[te], p.argmax(axis=1)): cm[t, q] += 1
    conf[name] = cm.tolist()

# per-sample predictions
with open('results/test_predictions.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['file', 'seq', 'label', 'pred_lr', 'p_true_lr', 'ce_lr', 'pred_mlp', 'p_true_mlp', 'ce_mlp',
                'pred_ens', 'p_true_ens', 'ce_ens', 'max_conf_ens'])
    for i, r in enumerate(np.asarray(meta)[te]):
        w.writerow([r['file'], r['seq'], CLASSES[y[te][i]],
                    CLASSES[Plr[i].argmax()], f'{Plr[i, y[te][i]]:.6f}', f'{-math.log(Plr[i, y[te][i]] + 1e-12):.6f}',
                    CLASSES[Pmlp_te[i].argmax()], f'{Pmlp_te[i, y[te][i]]:.6f}', f'{-math.log(Pmlp_te[i, y[te][i]] + 1e-12):.6f}',
                    CLASSES[Pens[i].argmax()], f'{Pens[i, y[te][i]]:.6f}', f'{-math.log(Pens[i, y[te][i]] + 1e-12):.6f}',
                    f'{Pens[i].max():.6f}'])

json.dump(dict(summary=summary, confusion=conf, temperature=T, per_class=per_class,
               n_train=len(tr), n_val=len(va), n_test=len(te),
               class_counts={c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)},
               pca_explained=float(S[:K].sum() / S.sum())), open('results/metrics.json', 'w'), indent=2)

with open('results/curves.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['model', 'epoch', 'train_ce', 'val_ce', 'train_acc', 'val_acc'])
    for model, h in [('softmax', hist_lr), ('mlp', hist_mlp)]:
        for r in h: w.writerow([model, r['epoch'], r['train_ce'], r['val_ce'], r['train_acc'], r['val_acc']])

with open('results/per_class.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['model', 'cls', 'n', 'acc', 'ce']); w.writeheader(); w.writerows(per_class)

# correlation between CE and accuracy across training epochs
def corr(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1])
epoch_stats = {}
for model, h in [('softmax', hist_lr), ('mlp', hist_mlp)]:
    epoch_stats[model] = dict(corr_ce_acc=corr([r['val_ce'] for r in h], [r['val_acc'] for r in h]),
                              n_epochs=len(h))
json.dump(epoch_stats, open('results/epoch_stats.json', 'w'), indent=2)
print('epoch correlation', epoch_stats)
print('done')
