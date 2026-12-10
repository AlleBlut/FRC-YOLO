import random
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "parseq"))

from strhub.data.module import SceneTextDataModule
from strhub.models.utils import load_from_checkpoint


def get_latest_ckpt() -> Path:
    ckpts = sorted(
        (ROOT_DIR / "parseq" / "outputs").rglob("*.ckpt"),
        key=lambda p: p.stat().st_mtime,
    )
    if not ckpts:
        raise FileNotFoundError("No .ckpt files found in parseq/outputs/")
    best = [c for c in ckpts if c.name != "last.ckpt"]
    return best[-1] if best else ckpts[-1]


def load_samples(n: int = 25) -> list[tuple[Path, str | None]]:
    val_gt = ROOT_DIR / "data" / "parseq_lmdb" / "val_gt.txt"
    if val_gt.exists():
        pairs = []
        for line in val_gt.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                rel_path, label = line.split("\t", 1)
                img_path = ROOT_DIR / rel_path
                if img_path.exists():
                    pairs.append((img_path, label.strip()))
        random.shuffle(pairs)
        return pairs[:n]

    crops = list((ROOT_DIR / "data" / "crops_unlabeled").rglob("*.jpg"))
    random.shuffle(crops)
    return [(p, None) for p in crops[:n]]


def main():
    ckpt_path = get_latest_ckpt()
    print(f"Loaded checkpoint: {ckpt_path}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_from_checkpoint(str(ckpt_path)).eval().to(device)
    transform = SceneTextDataModule.get_transform(model.hparams.img_size)

    samples = load_samples(25)
    if not samples:
        raise FileNotFoundError("No test images found.")

    correct = 0
    total_with_gt = 0

    for idx, (img_path, gt) in enumerate(samples, 1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)

        with torch.inference_mode():
            probs = model(tensor).softmax(-1)
            preds, confs = model.tokenizer.decode(probs)

        pred = preds[0]
        digit_confs = confs[0][:-1]  # exclude EOS token
        conf = float(digit_confs.min().item()) if len(digit_confs) > 0 else 0.0

        status = ""
        color = (0, 255, 255)
        if gt is not None:
            total_with_gt += 1
            is_ok = pred == gt
            correct += int(is_ok)
            status = f" | GT: {gt} ({'OK' if is_ok else 'MISS'})"
            color = (0, 255, 0) if is_ok else (0, 80, 255)

        print(
            f"[{idx}/{len(samples)}] {img_path.name:<28} -> Pred: {pred:<5} ({conf:.1%}){status}"
        )

        # Upscale crop for viewing
        h, w = bgr.shape[:2]
        scale = max(1, int(420 / max(w, 1)))
        disp = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        banner = cv2.copyMakeBorder(
            disp, 45, 10, 10, 10, cv2.BORDER_CONSTANT, value=(20, 20, 20)
        )

        cv2.putText(
            banner,
            f"Pred: {pred} ({conf:.1%}){status}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )
        cv2.imshow("PARSeq Test (Space: Next | Q: Quit)", banner)
        if (cv2.waitKey(0) & 0xFF) in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    if total_with_gt > 0:
        print(
            f"\nSample Accuracy: {correct}/{total_with_gt} ({correct / total_with_gt:.1%})"
        )


if __name__ == "__main__":
    main()
