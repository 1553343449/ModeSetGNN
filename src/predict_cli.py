"""Rank candidate SMILES against a list of infrared vibrational modes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .chem import build_graph, generate_geometry, smiles_mol
from .mode_set import predict_modes
from .model import ModeSetGNN
from .spectra import match_peaks


def main():
    parser = argparse.ArgumentParser(description="使用 ModeSetGNN 对候选 SMILES 排序")
    parser.add_argument("--modes", type=Path, required=True, help="CSV，含 wavenumber,intensity")
    parser.add_argument("--candidates", type=Path, required=True, help="文本文件，每行一个 SMILES")
    parser.add_argument("--checkpoint", type=Path, required=True, help="推理权重")
    parser.add_argument("--out", type=Path, default=Path("outputs/prediction"))
    parser.add_argument("--tolerance", type=int, default=30, help="匹配容差（cm⁻¹）")
    parser.add_argument("--intensity-weight", type=float, default=0.15)
    parser.add_argument("--elements", help="已知重元素，逗号分隔，例如 C,O")
    parser.add_argument("--element-filter", choices=["exact", "allowed", "contains"], default="exact")
    parser.add_argument("--generate-geometry", action="store_true", help="兼容原选项。文本候选始终生成构象")
    args = parser.parse_args()
    if args.tolerance <= 0 or not 0 <= args.intensity_weight <= 1:
        parser.error("容差必须大于 0，强度权重必须在 0 到 1 之间")

    elements = None
    if args.elements is not None:
        elements = {x.strip().upper() for x in args.elements.split(",") if x.strip()}
        if not elements or elements - {"C", "N", "O", "F"}:
            parser.error("--elements 仅接受重元素 C、N、O、F")

    frame = pd.read_csv(args.modes)
    if frame.empty or not {"wavenumber", "intensity"} <= set(frame.columns):
        parser.error("模式 CSV 至少需要一行数据，且必须含 wavenumber,intensity 列")
    try:
        values = frame[["wavenumber", "intensity"]].to_numpy(dtype=float)
    except (TypeError, ValueError):
        parser.error("波数和强度必须为数值")
    if not np.isfinite(values).all() or (values[:, 1] < 0).any():
        parser.error("波数和强度必须为有限值，强度必须非负")
    query = [{"position": float(f), "height": float(i)} for f, i in values]
    weight = args.intensity_weight if (values[:, 1] > 0).any() else 0.0

    smiles_list = [line.strip() for line in args.candidates.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not smiles_list:
        parser.error("候选文件中没有 SMILES")

    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if cp.get("model_type") != "mode_set":
        parser.error("--checkpoint 需要 ModeSetGNN 推理权重")
    model = ModeSetGNN(cp["slots"], cp["hidden"], cp["use_length"], cp.get("num_layers", 1))
    model.load_state_dict(cp["state_dict"])
    model.eval()

    scored, failures = [], []
    filtered = 0
    for smiles in smiles_list:
        try:
            if elements is not None:
                mol = smiles_mol(smiles)
                heavy = {atom.GetSymbol().upper() for atom in mol.GetAtoms()} - {"H"}
                accepted = {
                    "exact": heavy == elements,
                    "allowed": heavy <= elements,
                    "contains": elements <= heavy,
                }[args.element_filter]
                if not accepted:
                    filtered += 1
                    continue
            numbers, coordinates, method = generate_geometry(smiles)
            graph = build_graph(smiles, numbers, coordinates)
        except (ValueError, RuntimeError) as exc:
            failures.append({"smiles": smiles, "error": str(exc)})
            continue

        predicted = predict_modes(model, graph, cp["params"], cp.get("presence_threshold", 0.5))
        match = match_peaks(query, predicted, args.tolerance, intensity_weight=weight)
        scored.append({
            "smiles": smiles, "formula": graph["formula"],
            "n_atoms": len(graph["atomic_numbers"]), "geometry_method": method,
            "predicted_modes": len(predicted), "matched": len(match["matches"]),
            "score": match["score"], "coverage": match["coverage"], "precision": match["precision"],
        })

    scored.sort(key=lambda row: -row["score"])
    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["smiles", "formula", "n_atoms", "geometry_method", "predicted_modes", "matched",
               "score", "coverage", "precision", "error"]
    pd.DataFrame(scored + failures, columns=columns).to_csv(
        args.out / "ranking.csv", index=False, encoding="utf-8-sig")
    summary = {
        "query_modes": len(query), "candidates_processed": len(scored) + len(failures),
        "candidates_input": len(smiles_list), "candidates_scored": len(scored),
        "candidates_filtered": filtered, "candidates_failed": len(failures),
        "effective_intensity_weight": weight, "tolerance_cm1": args.tolerance,
        "element_filter": args.element_filter if elements is not None else None,
        "top5_smiles": [row["smiles"] for row in scored[:5]],
        "top5_scores": [row["score"] for row in scored[:5]],
    }
    (args.out / "ranking.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已评分 {len(scored)} 个候选，筛除 {filtered} 个，失败 {len(failures)} 个")
    for index, row in enumerate(scored[:10], start=1):
        print(f'{index}. {row["smiles"]} score={row["score"]:.4f} matched={row["matched"]}')


if __name__ == "__main__":
    main()
