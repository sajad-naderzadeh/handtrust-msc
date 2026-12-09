"""Palm ROI datasets and deterministic transform builders."""
import json
import hashlib
import math
import random
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_transform(image_size=224, train=False, augmentation_arm="control", augmentation_probability=0.5):
    """Build preprocessing; quality corruptions are never train-time augmentation.

    The arm taxonomy follows the MSc draft: control has no synthetic
    corruption, photometric draws brightness/contrast only, and geometric
    draws rotation/translation only. Severity 3 remains evaluation-only.
    """
    steps = []
    if train:
        if augmentation_arm == "photometric":
            steps.append(transforms.RandomApply([transforms.RandomChoice([
                transforms.ColorJitter(brightness=(0.55, 0.75)),
                transforms.ColorJitter(contrast=(0.50, 0.70)),
            ])], p=augmentation_probability))
        elif augmentation_arm == "geometric":
            steps.append(transforms.RandomApply([
                transforms.RandomAffine(degrees=6, translate=(0.05, 0.05), fill=0),
            ], p=augmentation_probability))
        elif augmentation_arm != "control":
            raise ValueError("augmentation_arm must be control, photometric, or geometric.")
    steps += [transforms.Resize((image_size, image_size)), transforms.ToTensor(),
              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return transforms.Compose(steps)


class PalmDataset(Dataset):
    def __init__(self, root, split_file=None, partition=None, transform=None, metadata_file=None, sessions=None, label_unit="subject"):
        self.root, self.transform = Path(root), transform
        split = json.loads(Path(split_file).read_text()) if split_file else None
        ids = split["identities"][partition] if split and partition else sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.samples, self.sample_metadata = [], []
        if metadata_file:
            try:
                from .protocols import read_metadata
            except ImportError:
                from protocols import read_metadata
            allowed_sessions = set(map(str, sessions)) if sessions else None
            records = [row for row in read_metadata(metadata_file) if row["subject_id"] in ids and (allowed_sessions is None or row["session_id"] in allowed_sessions)]
            if label_unit == "palm":
                label_keys = sorted({f"{row['subject_id']}:{row['palm_id']}" for row in records})
                label_for = lambda row: f"{row['subject_id']}:{row['palm_id']}"
            elif label_unit == "subject":
                label_keys = sorted({row["subject_id"] for row in records})
                label_for = lambda row: row["subject_id"]
            else:
                raise ValueError("label_unit must be subject or palm.")
            self.label_map = {key: index for index, key in enumerate(label_keys)}
            for row in records:
                self.samples.append((self.root / row["image_id"], self.label_map[label_for(row)]))
                self.sample_metadata.append(row)
        else:
            self.label_map = {identity: i for i, identity in enumerate(ids)}
            for identity in ids:
                files = split["files"][identity] if split else [str(p.relative_to(self.root)) for p in (self.root / identity).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
                self.samples.extend((self.root / f, self.label_map[identity]) for f in files)
                self.sample_metadata.extend({"subject_id": identity, "image_id": f} for f in files)
        if not self.samples: raise ValueError("No images found for requested partition.")

    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return (self.transform(image) if self.transform else image), label, str(path)


class CorruptedPalmDataset(PalmDataset):
    """Apply one declared synthetic corruption before normal preprocessing."""
    def __init__(self, *args, corruption, level, base_seed=2026, **kwargs):
        super().__init__(*args, **kwargs); self.corruption, self.level, self.base_seed = corruption, level, base_seed
    def __getitem__(self, index):
        try:
            from .corruptions import corrupt
        except ImportError:  # direct execution from src/
            from corruptions import corrupt
        path, label = self.samples[index]
        token = f"{self.base_seed}|{path}|{self.corruption}|{self.level}".encode()
        seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
        image = corrupt(Image.open(path).convert("RGB"), self.corruption, self.level, np.random.default_rng(seed))
        return (self.transform(image) if self.transform else image), label, str(path)


class PKBatchSampler:
    """Deterministic P-identity × K-image batches for batch-hard triplet loss."""
    def __init__(self, labels, identities_per_batch, samples_per_identity, seed=2026):
        self.labels = list(labels)
        self.p, self.k, self.seed, self.epoch = identities_per_batch, samples_per_identity, seed, 0
        if self.p < 2 or self.k < 2: raise ValueError("P×K sampling needs at least two identities and two samples per identity.")
        self.by_label = {}
        for index, label in enumerate(self.labels): self.by_label.setdefault(label, []).append(index)
        if len(self.by_label) < self.p: raise ValueError("Not enough identities for identities_per_batch.")
        if any(len(indices) < 2 for indices in self.by_label.values()): raise ValueError("Every training identity needs at least two images.")
        self.batches = max(1, math.ceil(len(self.labels) / (self.p * self.k)))

    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return self.batches
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        identities = list(self.by_label)
        for _ in range(self.batches):
            selected = rng.sample(identities, self.p)
            batch = []
            for label in selected:
                choices = self.by_label[label]
                batch.extend(rng.sample(choices, self.k) if len(choices) >= self.k else rng.choices(choices, k=self.k))
            rng.shuffle(batch)
            yield batch
