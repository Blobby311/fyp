"""Make the Grad-CAM example figures for the report (Figures 4.17 and 4.18).

Put this file next to app.py and vit_fyp_best.pth, then run in the VS Code terminal:

    python gradcam_examples.py --test_dir "D:\\path\\to\\test_images"

--test_dir must hold one sub-folder per TRUE class, named exactly:
    Authentic   Photo-edited   AI-generated
(test images only, never training images).

It uses the same single centre crop and the same Grad-CAM code as app.py, picks
2 correctly classified and 2 misclassified images per class at random (fixed seed),
and saves two figures:
    fig_4_17_correct.png        fig_4_18_misclassified.png
and a table gradcam_examples.csv with the file name, true class, prediction and confidence.
"""
import argparse, ast, random, re
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

# ---- reuse the functions in app.py without starting the Streamlit page ----
src = (HERE / "app.py").read_text(encoding="utf-8")
tree = ast.parse(src)
keep = []
for node in tree.body:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        if "streamlit" in ast.dump(node):
            continue
        keep.append(node)
    elif isinstance(node, ast.Assign):
        try:
            if re.search(r"\bst\.", ast.unparse(node.value)):
                continue
        except Exception:
            pass
        keep.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in {
        "build_model", "to_landscape_padded", "center_coords", "_n_tiles", "tile_coords", "cut_tiles",
        "native_crop", "preprocess", "predict_crops", "predict_image", "_reshape_transform", "load_cam",
        "tile_cams", "_edge_window", "stitch_cam", "rot_back", "overlay_cam"}:
        node.decorator_list = []
        keep.append(node)
    elif isinstance(node, ast.ClassDef) and node.name == "_LogitsOnly":
        keep.append(node)
    elif isinstance(node, ast.Assign):
        keep.append(node)
ns = {"__name__": "appfuncs"}
exec(compile(ast.Module(body=keep, type_ignores=[]), "app_funcs", "exec"), ns)


_MODEL = []


def load_model():
    if not _MODEL:
        m = ns["build_model"]()
        m.load_state_dict(torch.load(HERE / "vit_fyp_best.pth", map_location="cpu"))
        _MODEL.append(m.eval())
    return _MODEL[0]


# app.py's own load_model / load_cam were Streamlit-cached; give them cached versions here
import functools
ns["load_model"] = load_model
ns["load_cam"] = functools.lru_cache(maxsize=None)(ns["load_cam"])


def run_one(model, path):
    """Single centre crop, same as the reported results. Returns label index, probs, crop and heatmap."""
    image = Image.open(path).convert("RGB")
    with torch.no_grad():
        tile_probs, coords, arr = ns["predict_image"](model, image, False)
    probs = tile_probs.mean(axis=0)
    idx = int(np.argmax(probs))
    crops = ns["cut_tiles"](arr, coords)
    cams = ns["tile_cams"](crops, idx)
    heat = ns["overlay_cam"](crops[0], cams[0])
    return idx, probs, crops[0], heat


def figure(rows, title, out):
    n = len(rows)
    if n == 0:
        print("nothing to plot for", out); return
    fig, axes = plt.subplots(n, 2, figsize=(7.2, 2.4 * n))
    axes = np.atleast_2d(axes)
    for r, (crop, heat, caption) in enumerate(rows):
        axes[r, 0].imshow(crop); axes[r, 1].imshow(heat)
        axes[r, 0].set_title("Original crop", fontsize=8)
        axes[r, 1].set_title(caption, fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / out, dpi=200)
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--per_class", type=int, default=2)
    ap.add_argument("--scan", type=int, default=120, help="images scanned per class")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--show_above", type=float, default=0.15, help="heatmap display threshold (app.py uses 0.45; lower shows more of the map)")
    a = ap.parse_args()
    random.seed(a.seed)
    ns["CAM_SHOW_ABOVE"] = a.show_above
    labels = ["Authentic", "Photo-edited", "AI-generated"]
    model = load_model()
    correct, wrong, table = [], [], []
    for ti, name in enumerate(labels):
        dirs = [d for d in Path(a.test_dir).rglob(name) if d.is_dir()]
        base = dirs[0] if dirs else Path(a.test_dir) / name
        files = [p for p in base.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}]
        print(name, "folder:", base, "images found:", len(files))
        random.shuffle(files)
        c, w = [], []
        for p in files[:a.scan]:
            if len(c) >= a.per_class and len(w) >= a.per_class:
                break
            try:
                idx, probs, crop, heat = run_one(model, p)
            except Exception as e:
                print("skip", p.name, e); continue
            item = (crop, heat, f"True: {name}\nPredicted: {labels[idx]} ({probs[idx]*100:.0f}%)")
            if idx == ti and len(c) < a.per_class:
                c.append(item); table.append((p.name, name, labels[idx], round(float(probs[idx]), 3), "correct"))
            elif idx != ti and len(w) < a.per_class:
                w.append(item); table.append((p.name, name, labels[idx], round(float(probs[idx]), 3), "misclassified"))
        correct += c; wrong += w
    if not correct and not wrong:
        raise SystemExit("No images found. Check --test_dir contains the three class folders with images.")
    figure(correct, "Grad-CAM: correctly classified test images", "fig_4_17_correct.png")
    figure(wrong, "Grad-CAM: misclassified test images", "fig_4_18_misclassified.png")
    pd.DataFrame(table, columns=["file", "true", "predicted", "confidence", "result"]).to_csv(HERE / "gradcam_examples.csv", index=False)
    print("saved gradcam_examples.csv")


if __name__ == "__main__":
    main()
