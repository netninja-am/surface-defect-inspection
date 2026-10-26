"""
Training and evaluation pipeline for the Defect Inspection Report Transformer.
"""

import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from language.tokenizer import ReportTokenizer
from language.transformer import InspectionReportTransformer


# Industrial domain defect inspection logs labeled with (Severity, Action)
# Severity: 0=Negligible, 1=Minor, 2=Major, 3=Critical
# Action: 0=Pass, 1=Re-Inspect, 2=Rework, 3=Scrap
INSPECTION_DATASET = [
    # Negligible / Pass
    ("Clean uniform steel surface, no visible irregularities or scratches.", 0, 0),
    ("Standard mill finish with negligible surface roughness variation.", 0, 0),
    ("Microscopic luster variation within permissible QA tolerance limits.", 0, 0),
    ("Defect-free cold rolled strip, certified for automotive exterior.", 0, 0),
    ("Optimal texture profile, no scale or inclusions observed.", 0, 0),
    ("Consistent surface reflectivity across entire coil width.", 0, 0),
    ("Passed automated optical inspection with zero defect triggers.", 0, 0),

    # Minor / Re-Inspect
    ("Slight isolated pitting near coil edge, requires secondary check.", 1, 1),
    ("Faint longitudinal water stain on top surface, re-inspect after dry.", 1, 1),
    ("Shallow scratch detected, verify whether depth exceeds 0.05mm limit.", 1, 1),
    ("Small localized patch with mild discoloration, send for manual review.", 1, 1),
    ("Minor oxide film accumulation, secondary inspection advised.", 1, 1),
    ("Subtle rolling streak observed, check thickness calibration.", 1, 1),
    ("Marginal surface haze near batch tail, re-run optical profiler.", 1, 1),

    # Major / Rework
    ("Moderate rolled-in scale clusters observed, buffing and grind rework required.", 2, 2),
    ("Continuous surface scratches spanning 1.5 meters, route to polishing line.", 2, 2),
    ("Medium-depth inclusion particles embedded in sheet, grinding necessary.", 2, 2),
    ("Widespread patch defects requiring chemical pickling and surface reconditioning.", 2, 2),
    ("Localized surface abrasion caused by guide roller, send for surface rework.", 2, 2),
    ("Excessive oil residue with adherent metallic flakes, clean and re-mill.", 2, 2),
    ("Periodic chatter marks across strip, surface resurfacing required.", 2, 2),

    # Critical / Scrap
    ("Severe crazing network propagating across structural plate, high rupture risk.", 3, 3),
    ("Deep penetrating cracks observed under tension, immediate scrap mandated.", 3, 3),
    ("Heavy rolled-in foreign slag inclusions, structure integrity compromised.", 3, 3),
    ("Catastrophic surface tearing and delamination, reject coil and scrap.", 3, 3),
    ("Extensive interconnected fissures along rolling direction, scrap immediately.", 3, 3),
    ("Deep gauge gouge penetrating through 40% of sheet thickness, scrap order.", 3, 3),
    ("Severe metallurgical inclusion cluster causing brittle fracturing, scrap.", 3, 3),
]


class ReportDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int, int]], tokenizer: ReportTokenizer):
        self.samples = samples
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        text, severity, action = self.samples[idx]
        input_ids, attention_mask = self.tokenizer.encode(text)
        return input_ids, attention_mask, severity, action


def train_transformer(
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "weights",
    results_dir: str = "results",
) -> Dict[str, object]:
    print(f"--> Initializing Transformer Report Encoder training on {device}...")

    texts = [s[0] for s in INSPECTION_DATASET]
    tokenizer = ReportTokenizer(max_len=32)
    tokenizer.build_vocab(texts)

    # Save tokenizer vocab
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    vocab_path = Path(save_dir) / "vocab.json"
    with open(vocab_path, "w") as f:
        json.dump(tokenizer.vocab, f, indent=2)

    # 80/20 train/val split
    import numpy as np
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(INSPECTION_DATASET))
    split_idx = int(0.75 * len(INSPECTION_DATASET))

    train_samples = [INSPECTION_DATASET[i] for i in indices[:split_idx]]
    val_samples = [INSPECTION_DATASET[i] for i in indices[split_idx:]]

    train_ds = ReportDataset(train_samples, tokenizer)
    val_ds = ReportDataset(val_samples, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = InspectionReportTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=4,
        d_ff=128,
        num_layers=2,
        max_len=32,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_acc_sev": [], "val_acc_act": []}
    best_acc = 0.0
    best_weights_path = Path(save_dir) / "transformer_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for input_ids, mask, y_sev, y_act in train_loader:
            input_ids, mask = input_ids.to(device), mask.to(device)
            y_sev, y_act = y_sev.to(device), y_act.to(device)

            optimizer.zero_grad()
            pred_sev, pred_act, _ = model(input_ids, mask)

            loss_sev = criterion(pred_sev, y_sev)
            loss_act = criterion(pred_act, y_act)
            loss = loss_sev + loss_act

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        correct_sev = 0
        correct_act = 0
        total_val = 0

        with torch.no_grad():
            for input_ids, mask, y_sev, y_act in val_loader:
                input_ids, mask = input_ids.to(device), mask.to(device)
                pred_sev, pred_act, _ = model(input_ids, mask)

                correct_sev += (pred_sev.argmax(dim=-1) == y_sev.to(device)).sum().item()
                correct_act += (pred_act.argmax(dim=-1) == y_act.to(device)).sum().item()
                total_val += y_sev.size(0)

        acc_sev = correct_sev / total_val
        acc_act = correct_act / total_val

        history["train_loss"].append(train_loss)
        history["val_acc_sev"].append(acc_sev)
        history["val_acc_act"].append(acc_act)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] Loss: {train_loss:.4f} | Sev Acc: {acc_sev*100:5.1f}% | Act Acc: {acc_act*100:5.1f}%")

        if (acc_sev + acc_act) / 2 > best_acc:
            best_acc = (acc_sev + acc_act) / 2
            torch.save(model.state_dict(), best_weights_path)

    torch.save(model.state_dict(), Path(save_dir) / "transformer_final.pt")

    metrics_file = Path(results_dir) / "metrics" / "transformer_metrics.json"
    result_data = {
        "best_combined_acc": float(best_acc),
        "history": history,
        "vocab_size": tokenizer.vocab_size,
    }
    with open(metrics_file, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"Transformer training finished. Best Acc: {best_acc*100:.2f}%.")
    return result_data


if __name__ == "__main__":
    train_transformer()

