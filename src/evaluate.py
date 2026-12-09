"""Verification metrics, plots, corruption sweeps, and calibration evaluation."""
import argparse, json, random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np, torch, yaml
from sklearn.metrics import det_curve, roc_curve
from torch.utils.data import DataLoader
try:
    from .datasets import PalmDataset, CorruptedPalmDataset, build_transform
    from .models import PalmEmbedder
    from .reliability import fit_calibrator, calibrated_probability, ece_brier, risk_coverage, laplacian_variance, quality_risk_coverage
except ImportError:  # direct execution: python src/evaluate.py
    from datasets import PalmDataset, CorruptedPalmDataset, build_transform
    from models import PalmEmbedder
    from reliability import fit_calibrator, calibrated_probability, ece_brier, risk_coverage, laplacian_variance, quality_risk_coverage
from PIL import Image


def manifest_role_plan(manifest, corruption=None, level=None):
    """Validate a fixed manifest and state which side receives corruption.

    Protocol D's primary analysis is deliberately asymmetric: the enrolment
    image remains clean and only the query is synthetically corrupted.
    """
    protocol = str(manifest.get("protocol", "")).upper()
    pairs = manifest.get("pairs", [])
    if not pairs:
        raise ValueError("Manifest contains no pairs.")
    if corruption is not None and (protocol != "D" or level is None):
        raise ValueError("Synthetic query corruption requires a Protocol-D manifest and --level.")
    if protocol == "D" and corruption is None:
        raise ValueError("Protocol D needs a declared --corruption and --level.")
    if any("left_image_id" not in row or "right_image_id" not in row or row.get("label") not in (0, 1) for row in pairs):
        raise ValueError("Each manifest pair needs left_image_id, right_image_id, and binary label.")
    return {
        "protocol": protocol,
        "enrolment_ids": sorted({row["left_image_id"] for row in pairs}),
        "query_ids": sorted({row["right_image_id"] for row in pairs}),
        "corrupt_query_only": corruption is not None,
    }


@torch.inference_mode()
def embed_manifest_paths(model, root, image_ids, transform, batch_size=64, corruption=None, level=None, seed=2026):
    """Embed manifest image IDs, applying an optional stable corruption first."""
    if corruption is not None:
        try:
            from .corruptions import corrupt_for_image
        except ImportError:
            from corruptions import corrupt_for_image
    root = Path(root); device = next(model.parameters()).device
    ids, tensors = [], []
    for image_id in sorted(set(image_ids)):
        image = Image.open(root / image_id).convert("RGB")
        if corruption is not None:
            image = corrupt_for_image(image, image_id, corruption, level, seed)
        ids.append(image_id); tensors.append(transform(image))
    result = {}
    for start in range(0, len(ids), batch_size):
        batch = torch.stack(tensors[start:start + batch_size]).to(device)
        vectors = model(batch).cpu().numpy()
        result.update(zip(ids[start:start + batch_size], vectors))
    return result


def score_manifest(model, root, manifest, transform, batch_size=64, corruption=None, level=None, seed=2026):
    """Return cosine scores in manifest order without resampling any pairs."""
    plan = manifest_role_plan(manifest, corruption, level)
    enrolled = embed_manifest_paths(model, root, plan["enrolment_ids"], transform, batch_size, seed=seed)
    queries = embed_manifest_paths(model, root, plan["query_ids"], transform, batch_size, corruption, level, seed)
    rows = manifest["pairs"]
    scores = np.asarray([float(np.dot(enrolled[row["left_image_id"]], queries[row["right_image_id"]])) for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    return scores, labels, rows

def verification_metrics(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    fpr, tpr, thresholds = roc_curve(labels, scores); fnr = 1-tpr
    i = np.argmin(np.abs(fpr-fnr)); result = {"eer": float((fpr[i]+fnr[i])/2)}
    for target in (.01, .001):
        valid = np.where(fpr <= target)[0]; result[f"fnmr_at_fmr_{target}"] = float(fnr[valid[-1]]) if len(valid) else 1.0
    return result


def validation_threshold(scores, labels, operating_point="eer"):
    """Choose a decision threshold solely from validation pairs."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    if operating_point == "eer":
        index = int(np.argmin(np.abs(fpr - fnr)))
    elif operating_point.startswith("fmr_"):
        target = float(operating_point.removeprefix("fmr_"))
        valid = np.flatnonzero(fpr <= target)
        if not len(valid): raise ValueError(f"No validation threshold satisfies FMR <= {target}.")
        index = int(valid[-1])
    else:
        raise ValueError("operating_point must be 'eer' or 'fmr_<rate>'")
    return float(thresholds[index]), {"operating_point": operating_point, "validation_fmr": float(fpr[index]), "validation_fnmr": float(fnr[index])}

def sample_pairs(embeddings, labels, genuine_per_id=20, impostors=10000, seed=2026, return_pairs=False):
    rng = random.Random(seed); by_id = {}
    for i, label in enumerate(labels): by_id.setdefault(label, []).append(i)
    pairs = []
    for indices in by_id.values():
        possible = [(a,b) for n,a in enumerate(indices) for b in indices[n+1:]]; rng.shuffle(possible)
        pairs += [(a,b,1) for a,b in possible[:genuine_per_id]]
    ids = list(by_id)
    if len(ids) < 2 and impostors:
        raise ValueError("Impostor-pair sampling needs at least two identities.")
    if impostors is None: impostors = len(pairs)
    for _ in range(impostors):
        a,b = rng.sample(ids, 2); pairs.append((rng.choice(by_id[a]), rng.choice(by_id[b]), 0))
    scores = [float(np.dot(embeddings[a], embeddings[b])) for a,b,_ in pairs]
    result = np.asarray(scores), np.asarray([y for *_,y in pairs])
    return (*result, pairs) if return_pairs else result

@torch.inference_mode()
def embed(model, dataset, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = next(model.parameters()).device; all_e, all_y = [], []
    for x,y,_ in loader: all_e.append(model(x.to(device)).cpu().numpy()); all_y.extend(y.numpy())
    return np.vstack(all_e), np.asarray(all_y)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint")
    p.add_argument("--manifest", help="Fixed Protocol A/B/D JSON manifest to score.")
    p.add_argument("--validation-manifest", help="Clean validation manifest used only to select the threshold.")
    p.add_argument("--corruption", choices=("brightness", "contrast", "blur", "noise", "jpeg", "rotate", "translate"))
    p.add_argument("--level", type=int, choices=(1, 2, 3))
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config)); ckpt_path = args.checkpoint or cfg["train"]["checkpoint"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PalmEmbedder(cfg["model"]["embedding_dim"], False).to(device); model.load_state_dict(ckpt["model"]); model.eval()
    d, ev = cfg["data"], cfg["evaluation"]
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        scores, labels, rows = score_manifest(model, d["root"], manifest, build_transform(d["image_size"]), corruption=args.corruption, level=args.level, seed=cfg["seed"])
        output = {"protocol": manifest.get("protocol"), "metrics": verification_metrics(scores, labels), "pairs": [{**row, "score": float(score)} for row, score in zip(rows, scores)]}
        if args.validation_manifest:
            validation = json.loads(Path(args.validation_manifest).read_text())
            vs, vy, _ = score_manifest(model, d["root"], validation, build_transform(d["image_size"]), seed=cfg["seed"])
            threshold, threshold_report = validation_threshold(vs, vy, ev.get("threshold_operating_point", "fmr_0.01"))
            output["threshold"] = {"value": threshold, **threshold_report}
            output["risk_coverage"] = risk_coverage(scores, labels, threshold)
        out = Path("results") / cfg["experiment"]
        out.mkdir(parents=True, exist_ok=True)
        suffix = f"protocol_{manifest.get('protocol', 'unknown').lower()}" + (f"_{args.corruption}_{args.level}" if args.corruption else "")
        (out / f"{suffix}.json").write_text(json.dumps(output, indent=2))
        print(json.dumps(output["metrics"], indent=2)); print(f"Wrote {out / f'{suffix}.json'}")
        return
    val = PalmDataset(d["root"], d["split_file"], "val", build_transform(d["image_size"]))
    test = PalmDataset(d["root"], d["split_file"], "test", build_transform(d["image_size"]))
    val_s,val_y = sample_pairs(*embed(model,val), ev["pairs_per_identity"], ev["impostor_pairs"], cfg["seed"])
    test_s,test_y,pairs = sample_pairs(*embed(model,test), ev["pairs_per_identity"], ev["impostor_pairs"], cfg["seed"]+1, return_pairs=True)
    threshold, threshold_report = validation_threshold(val_s, val_y, ev.get("threshold_operating_point", "eer"))
    # Balanced validation pair sampling makes calibration's reference prevalence explicit.
    cal_s, cal_y = sample_pairs(*embed(model,val), ev["pairs_per_identity"], None, cfg["seed"])
    cal = fit_calibrator(cal_s, cal_y, ev["calibration"], ev.get("platt_c", 1e6)); probs = calibrated_probability(cal,test_s)
    image_quality = [laplacian_variance(Image.open(path)) for path, _ in test.samples]
    pair_quality = [(image_quality[a] + image_quality[b]) / 2 for a,b,_ in pairs]
    output = {"test": verification_metrics(test_s,test_y), "calibration": {**ece_brier(probs,test_y), "method": ev["calibration"], "platt_c": ev.get("platt_c", 1e6), "validation_pair_prevalence": float(cal_y.mean()), "warning": "Probabilities are conditional on the sampled pair prevalence and are not deployment probabilities."}, "risk_coverage": risk_coverage(test_s,test_y,threshold), "quality_risk_coverage": quality_risk_coverage(test_s,test_y,pair_quality,threshold), "threshold": {"value": threshold, **threshold_report}}
    # Same fixed pairing procedure per condition makes ΔEER directly comparable.
    clean_eer = output["test"]["eer"]; corruption_rows = []
    for kind in ("brightness", "contrast", "blur", "noise", "jpeg", "rotate", "translate"):
        for level in (1, 2, 3):
            corrupted = CorruptedPalmDataset(d["root"], d["split_file"], "test", build_transform(d["image_size"]), corruption=kind, level=level, base_seed=cfg["seed"])
            scores, labels = sample_pairs(*embed(model, corrupted), ev["pairs_per_identity"], ev["impostor_pairs"], cfg["seed"]+1)
            metrics = verification_metrics(scores, labels)
            corruption_rows.append({"corruption": kind, "level": level, "eer": metrics["eer"], "delta_eer": metrics["eer"] - clean_eer})
    output["corruptions"] = corruption_rows
    # Dataset B has no shared split or fine-tuning. Its identity folders are used only for pairs.
    cross_root = Path(ev.get("cross_dataset_root", ""))
    if cross_root.is_dir():
        cross = PalmDataset(cross_root, transform=build_transform(d["image_size"]))
        cs, cy = sample_pairs(*embed(model, cross), ev["pairs_per_identity"], ev["impostor_pairs"], cfg["seed"]+2)
        cross_metrics = verification_metrics(cs, cy)
        output["cross_dataset"] = {**cross_metrics, "delta_eer": cross_metrics["eer"] - clean_eer, "protocol": "No fine-tuning on dataset B."}
    else:
        output["cross_dataset"] = {"status": "skipped", "reason": f"Dataset directory unavailable: {cross_root}"}
    out = Path("results") / cfg["experiment"]; out.mkdir(parents=True, exist_ok=True); (out/"metrics.json").write_text(json.dumps(output,indent=2))
    import csv
    with (out / "corruptions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=corruption_rows[0])
        writer.writeheader(); writer.writerows(corruption_rows)
    fpr,fnr,_ = det_curve(test_y,test_s); plt.figure(); plt.plot(fpr,fnr); plt.xscale("log"); plt.yscale("log"); plt.xlabel("FMR"); plt.ylabel("FNMR"); plt.grid(); plt.savefig(out/"det.png",dpi=160,bbox_inches="tight"); plt.close()
    plt.figure(); plt.hist(test_s[test_y==1],bins=40,alpha=.65,label="genuine"); plt.hist(test_s[test_y==0],bins=40,alpha=.65,label="impostor"); plt.legend(); plt.xlabel("cosine similarity"); plt.savefig(out/"scores.png",dpi=160,bbox_inches="tight"); plt.close()
    curve = output["calibration"]["curve"]
    plt.figure(); plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect"); plt.plot(curve["mean_probability"], curve["fraction_positive"], marker="o", label="test"); plt.xlabel("mean predicted probability"); plt.ylabel("observed genuine fraction"); plt.legend(); plt.savefig(out/"reliability.png", dpi=160, bbox_inches="tight"); plt.close()
    print(json.dumps(output["test"], indent=2)); print(f"Wrote {out}")

if __name__ == "__main__": main()
