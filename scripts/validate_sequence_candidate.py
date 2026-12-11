"""Compare a supervised temporal network with the frozen Round 2 v010 candidate."""
import argparse
import copy
import json
from time import perf_counter

# Load PyTorch's native runtime before the tree-model libraries on macOS.
import torch
from torch import nn
from torch.nn import functional as F

from build_round2_candidate import (
    PROCESSED, RAW, REFERENCE, ROOT, decode, file_hash, load_features, load_source, np, pd,
    sample_ids, strict_swaps, write_candidate,
)
from refine_round2_decisions import macro_f1, normalized
from round2_sequences import CHANNELS, TICKS
from validate_motion_candidate import add_motion, load_thin, local_view, normalize, thinned_view
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION
from validate_round2_specialists import GROUPS


class Sequences:
    def __init__(self, split):
        with np.load(PROCESSED / f"{split}_sequences.npz", allow_pickle=False) as archive:
            self.ids = pd.Index(archive["ids"])
            self.values = archive["values"]
            if (list(archive["channels"]) != list(CHANNELS)
                    or self.values.shape != (len(self.ids), len(CHANNELS), TICKS)
                    or not self.ids.is_unique):
                raise ValueError(f"Sequence cache schema differs for {split}")

    def positions(self, ids):
        positions = self.ids.get_indexer(ids)
        if np.any(positions < 0):
            raise ValueError("Sequence cache is missing ship IDs")
        return positions


class TabularEncoder:
    def __init__(self, frame, columns):
        self.categorical = [
            col for col in columns
            if isinstance(frame[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(frame[col])
            or pd.api.types.is_string_dtype(frame[col])
        ]
        self.numeric = [col for col in columns if col not in self.categorical]
        values = frame[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan)
        self.missing = np.isfinite(values).mean(axis=0) < 0.995
        self.center = np.zeros(len(self.numeric), dtype=np.float32)
        self.scale = np.ones(len(self.numeric), dtype=np.float32)
        for j, col in enumerate(values.T):
            valid = col[np.isfinite(col)]
            if len(valid):
                q10, q50, q90 = np.quantile(valid, [0.1, 0.5, 0.9])
                self.center[j] = q50
                self.scale[j] = max(q90 - q10, 0.05)
        self.categories = self.one_hot(frame).columns

    def one_hot(self, frame):
        return pd.get_dummies(frame[self.categorical].astype("string").fillna("NA"), dtype=np.float32)

    def transform(self, frame):
        raw = frame[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan)
        missing = ~np.isfinite(raw)
        values = np.where(missing, 0, (raw - self.center) / self.scale).clip(-6, 6)
        cats = self.one_hot(frame).reindex(columns=self.categories, fill_value=0).to_numpy(dtype=np.float32)
        return np.column_stack([values, missing[:, self.missing].astype(np.float32), cats])


class TrajectoryNet(nn.Module):
    def __init__(self, features, n_classes):
        super().__init__()
        width = 32
        self.initial = nn.Sequential(
            nn.Conv1d(len(CHANNELS), width, 5, padding=2, stride=2),
            nn.GroupNorm(8, width), nn.GELU(),
        )
        self.residual = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation),
                nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(0.12),
            )
            for dilation in (1, 2, 4)
        ])
        self.tabular = nn.Sequential(
            nn.Linear(features, 144), nn.LayerNorm(144), nn.GELU(), nn.Dropout(0.21),
            nn.Linear(144, 96), nn.LayerNorm(96), nn.GELU(),
        )
        self.joint = nn.Sequential(
            nn.Linear(width * 6 + 96, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.22),
        )
        self.class_head = nn.Linear(128, n_classes)
        self.group_head = nn.Linear(128, len(GROUPS))

    def forward(self, sequence, tabular):
        x = self.initial(sequence)
        for block in self.residual:
            x = x + block(x)
        time = x.shape[-1]
        motions = torch.cat((x.mean(-1), x.amax(-1), x.reshape(len(x), x.shape[1], 4, time // 4).mean(-1).flatten(1)), dim=1)
        combined = self.joint(torch.cat((motions, self.tabular(tabular)), dim=1))
        return self.class_head(combined), self.group_head(combined)


def fit_model(clean, thin, clean_seq, thin_seq, labels, classes, columns, epochs, threads, seed=917, pretrained_state=None):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = TabularEncoder(pd.concat([clean, thin]), columns)
    clean_tab, thin_tab = enc.transform(clean), enc.transform(thin)
    clean_pos, thin_pos = clean_seq.positions(clean.index), thin_seq.positions(thin.index)
    counts = np.bincount(labels, minlength=len(classes))
    if not counts.min():
        raise ValueError("Sequence training split must contain all classes")
    prior = torch.tensor(np.log(counts / counts.sum()) * 0.8, dtype=torch.float32)
    mapping = {label: i for i, group in enumerate(GROUPS) for label in group}
    group = np.asarray([mapping[name] for name in classes], dtype=np.int64)[labels]
    model = TrajectoryNet(len(clean_tab[0]), len(classes))
    if pretrained_state is not None:
        allowed={k:v for k,v in pretrained_state.items() if k.startswith(('initial.','residual.'))}
        if not allowed or set(allowed)!=set(k for k in model.state_dict() if k.startswith(('initial.','residual.'))):
            raise ValueError('Pretraining must cover the complete trajectory encoder')
        model.load_state_dict(allowed,strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    start = perf_counter()
    averaged = None
    averaged_epochs = 0
    for epoch in range(epochs):
        model.train()
        sum_loss = 0.0
        batch_count = 0
        for batch in np.array_split(rng.permutation(len(labels)), max(1, int(np.ceil(len(labels) / 256)))):
            use_thin = rng.random(len(batch)) < 0.38
            seq = clean_seq.values[clean_pos[batch]].astype(np.float32)
            seq[use_thin] = thin_seq.values[thin_pos[batch[use_thin]]].astype(np.float32)
            tab = clean_tab[batch].copy()
            tab[use_thin] = thin_tab[batch[use_thin]]
            logits, family = model(torch.from_numpy(seq), torch.from_numpy(tab))
            loss = F.cross_entropy(logits + prior, torch.from_numpy(labels[batch].astype(np.int64)), label_smoothing=0.015)
            loss = loss + 0.15 * F.cross_entropy(family, torch.from_numpy(group[batch]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            sum_loss += loss.detach().item()
            batch_count += 1
        schedule.step()
        if epoch >= max(0, epochs - 5):
            with torch.no_grad():
                if averaged is None:
                    averaged = copy.deepcopy(model.state_dict())
                else:
                    for key, tensor in model.state_dict().items():
                        averaged[key].add_((tensor - averaged[key]) / (averaged_epochs + 1))
                averaged_epochs += 1
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}/{epochs}: loss {sum_loss / batch_count:.4f}, {perf_counter()-start:.1f}s", flush=True)
    model.load_state_dict(averaged)
    return model, enc


@torch.no_grad()
def predict(model, encoder, frame, sequences):
    model.eval()
    batches = []
    features = encoder.transform(frame)
    positions = sequences.positions(frame.index)
    for start in range(0, len(frame), 512):
        end = start + 512
        seq = sequences.values[positions[start:end]].astype(np.float32)
        logits, _ = model(torch.from_numpy(seq), torch.from_numpy(features[start:end]))
        batches.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(batches)


def blend(base, alternate, weight):
    return normalized(base + weight * (alternate - base))


def measure(panel, prediction):
    _, truth, classes, _, _, swaps = panel
    return macro_f1(truth, decode(prediction, classes, swaps), len(classes))


def select_weights(panels):
    classes = next(iter(panels.values()))[2]
    fixed = np.flatnonzero(classes == "identity_swap").item()
    weights = np.zeros(len(classes))

    def objective(w):
        scores = [measure(p, blend(p[3], p[4], w)) for p in panels.values()]
        return np.mean(scores) - 0.006 * np.mean(w ** 2)

    best = objective(weights)
    for _ in range(2):
        for index in range(len(weights)):
            if index == fixed:
                continue
            for value in (0, 0.25, 0.50, 0.70):
                proposed = weights.copy()
                proposed[index] = value
                score = objective(proposed)
                if score > best + 1e-7:
                    weights, best = proposed, score
    return weights


def make_panel(ids, truth, classes, baseline, p, swaps, excluded):
    keep = ~ids.isin(excluded)
    return (ids[keep].to_numpy(dtype=str), truth[keep], classes, baseline[keep], p[keep],
            swaps.loc[ids[keep]].to_numpy())


def run(name, epochs, threads):
    work = ROOT / "reports/grouped" / name
    work.mkdir(exist_ok=False)
    meta = json.loads((BASE / "summary.json").read_text())
    ref = json.loads((REFERENCE / "summary.json").read_text())
    bias = np.asarray(meta["base_bias"])
    source, labels = load_source()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    clean_seq, thin_seq = Sequences("train"), Sequences("thin65")
    probe = normalize(source.iloc[:50])
    columns = ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    columns = columns + [c for c in probe if c.startswith(("motion_", "dom_"))]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=source.index)
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    verify = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    dev = pd.read_csv(DEVELOPMENT / "fold_membership.csv", index_col="ship_id")
    excluded = verify.index[verify[["geographic", "temporal"]].eq("validation").any(axis=1)]
    results = {}
    for panel, roles in (("development", dev), ("verification", verify)):
        panels = {}
        for split in ("geographic", "temporal"):
            print(f"{panel} {split}: learning timed trajectories", flush=True)
            ids, truth, check, baseline, swaps = local_view(panel, split, meta, vessel_type, roles)
            if not np.array_equal(check, classes):
                raise ValueError("Archived class order differs")
            train_ids = roles.index[roles[split].eq("train")]
            model, encoder = fit_model(
                normalize(source.loc[train_ids]), normalize(thin.loc[train_ids]), clean_seq, thin_seq,
                y.loc[train_ids].to_numpy(), classes, columns, epochs, threads,
            )
            scores = normalized(predict(model, encoder, normalize(source.loc[ids]), clean_seq) * bias)
            skip = excluded if panel == "development" else pd.Index([])
            panels[f"{panel}_{split}"] = make_panel(ids, truth, classes, baseline, scores, swaps, skip)
            if panel == "development" and split == "temporal":
                thin_base, thin_swaps = thinned_view(ids, classes, meta, vessel_type)
                thin_p = normalized(predict(model, encoder, normalize(thin.loc[ids]), thin_seq) * bias)
                panels["development_thinned"] = make_panel(ids, truth, classes, thin_base, thin_p, thin_swaps, excluded)
        if panel == "development":
            candidates = [np.full(len(classes), w) for w in (0.25, 0.50, 0.70)] + [select_weights(panels)]
            weights = max(candidates, key=lambda w: np.mean([measure(p, blend(p[3], p[4], w)) for p in panels.values()]))
            print(f"Frozen development weights: {dict(zip(classes, weights.tolist()))}", flush=True)
        for key, p in panels.items():
            ids, truth, classes, base, alternate, swaps = p
            mixed = blend(base, alternate, weights)
            scores = {"v010": measure(p, base), "sequence_only": measure(p, alternate), "sequence_blend": measure(p, mixed)}
            print(f"{key}: {scores}", flush=True)
            results[key] = scores
            np.savez_compressed(work / f"{key}.npz", ids=ids, truth=truth, classes=classes,
                                v010=base, sequence_only=alternate, sequence_blend=mixed, swap_mask=swaps)
    changes = [row["sequence_blend"] - row["v010"] for key, row in results.items() if key.startswith("verification")]
    stress = results["development_thinned"]["sequence_blend"] - results["development_thinned"]["v010"]
    promote = min(changes) >= -0.004 and np.mean(changes) >= 0.008 and stress >= 0
    report = {"run": name, "baseline": BASE.name, "epochs": epochs, "weights": dict(zip(classes, weights.tolist())),
              "scores": results, "promotion_check_passed": bool(promote),
              "artifact_sha256": {p.name: file_hash(p) for p in work.glob("*.npz")}}
    (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verification gains: {changes}, thinned gain: {stress:.5f}, export: {promote}", flush=True)
    if not promote:
        return

    ids = sample_ids()
    test = add_motion(load_features("test").loc[ids], "test")
    peers = pd.concat([test, add_motion(load_features("unlabelled"), "unlabelled")], verify_integrity=True)
    model, encoder = fit_model(
        normalize(source), normalize(thin), clean_seq, thin_seq, y.to_numpy(), classes, columns, epochs, threads,
    )
    p = normalized(predict(model, encoder, normalize(test, peers), Sequences("test")) * bias)
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids.to_numpy(dtype=str)) or not np.array_equal(z["classes"], classes):
            raise ValueError("v010 test file has a different ID or label order")
        final = blend(z["prob"], p, weights)
    folder = write_candidate(name, ids, classes, final, strict_swaps("target", ids), report.copy())
    torch.save(model.state_dict(), folder / "sequence_model.pt")
    np.savez(folder / "tabular_encoder.npz", numeric=np.asarray(encoder.numeric), center=encoder.center,
             scale=encoder.scale, missing=encoder.missing, categorical=np.asarray(encoder.categorical),
             categories=encoder.categories.to_numpy(dtype=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum() or args.epochs < 6:
        parser.error("Use letters, numbers, underscores or dashes in the name and at least six epochs")
    run(args.name, args.epochs, args.threads)
