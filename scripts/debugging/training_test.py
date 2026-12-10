import json
from pathlib import Path
import cv2

root_dir = Path(__file__).resolve().parents[2]
LABELS_FILE = root_dir / "data/ocr_dataset/labels.jsonl"
records = []
if LABELS_FILE.exists():
    for line in LABELS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip().lstrip("\x00")
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue


kept = [True] * len(records)
idx = 0

while 0 <= idx < len(records):
    rec = records[idx]
    img_path = root_dir / rec["image_path"]
    img = cv2.imread(str(img_path))

    if img is None:
        kept[idx] = False
        idx += 1
        continue

    # Upscale small bumper crop 4x so digits are easy to read
    h, w = img.shape[:2]
    scale = max(1, int(400 / max(w, 1)))
    disp = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    # Add top banner with label and controls
    banner = cv2.copyMakeBorder(
        disp, 55, 10, 10, 10, cv2.BORDER_CONSTANT, value=(20, 20, 20)
    )
    status = "KEPT" if kept[idx] else "SKIPPED"
    color = (0, 255, 0) if kept[idx] else (0, 80, 255)

    cv2.putText(
        banner,
        f"[{idx + 1}/{len(records)}] Team: {rec['label']} ({rec['color']}) | {status}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )
    cv2.putText(
        banner,
        "N/Space: Next | A: Prev | S: Skip/Remove | Q: Quit & Save",
        (10, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
    )

    cv2.imshow("OCR Label Viewer", banner)
    key = cv2.waitKey(0) & 0xFF

    if key in (ord("q"), 27):  # Q or Esc
        break
    elif key == ord("a"):  # Previous
        idx = max(0, idx - 1)
    elif key in (ord("s"), 8, 127):  # S, Backspace, Delete -> mark skipped & advance
        kept[idx] = False
        idx += 1
    else:  # Any other key (Space, Enter, N, D) -> keep & advance
        kept[idx] = True
        idx += 1

cv2.destroyAllWindows()

# Save filtered labels if any were skipped
filtered = [r for r, k in zip(records, kept) if k]
if len(filtered) != len(records):
    LABELS_FILE.write_text(
        "\n".join(json.dumps(r) for r in filtered) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(filtered)}/{len(records)} kept labels to {LABELS_FILE}.")
else:
    print(f"Finished viewing {len(records)} labels (no changes made).")
