from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def pct(value: float) -> str:
    return f"{value * 100:.2f}\\%"


def latex_clean_table(metrics: pd.DataFrame) -> str:
    clean = metrics[metrics["method"] == "Clean"].copy()
    clean = clean.sort_values("accuracy", ascending=False)
    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Model & Akurasi Bersih & Macro-F1 \\\\",
        "\\midrule",
    ]
    for _, row in clean.iterrows():
        lines.append(f"{row['model']} & {pct(row['accuracy'])} & {pct(row['macro_f1'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def latex_attack_table(metrics: pd.DataFrame, method: str, epsilon_label: str) -> str:
    attack = metrics[
        (metrics["method"] == method) & (metrics["epsilon_label"] == epsilon_label)
    ].copy()
    attack = attack.sort_values("attack_success_rate", ascending=False)
    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Model & Akurasi Adversarial & ASR \\\\",
        "\\midrule",
    ]
    for _, row in attack.iterrows():
        lines.append(
            f"{row['model']} & {pct(row['adversarial_accuracy'])} & {pct(row['attack_success_rate'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def summarize_vulnerable_classes(output_dir: Path, top_n: int) -> pd.DataFrame:
    rows = []
    for file_path in sorted(output_dir.glob("class_vulnerability_*.csv")):
        df = pd.read_csv(file_path)
        if "class_asr" not in df.columns:
            continue
        tag = file_path.stem.replace("class_vulnerability_", "")
        top = df.sort_values(["class_asr", "attack_success"], ascending=False).head(top_n)
        for _, row in top.iterrows():
            rows.append(
                {
                    "scenario": tag,
                    "class_name": row.get("class_name", row["label"]),
                    "clean_correct": row["clean_correct"],
                    "attack_success": row["attack_success"],
                    "class_asr": row["class_asr"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--epsilon-label", default="8/255")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    metrics = pd.read_csv(output_dir / "metrics.csv")
    tables_dir = output_dir / "latex_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    (tables_dir / "clean_model_table.tex").write_text(
        latex_clean_table(metrics), encoding="utf-8"
    )
    for method in sorted(metrics["method"].unique()):
        if method == "Clean":
            continue
        safe = method.lower()
        (tables_dir / f"{safe}_{args.epsilon_label.replace('/', '_')}_attack_table.tex").write_text(
            latex_attack_table(metrics, method, args.epsilon_label), encoding="utf-8"
        )

    vulnerable = summarize_vulnerable_classes(output_dir, args.top_n)
    if not vulnerable.empty:
        vulnerable.to_csv(output_dir / "top_vulnerable_classes.csv", index=False)

    print(f"Wrote LaTeX tables to {tables_dir}")
    if not vulnerable.empty:
        print(f"Wrote {output_dir / 'top_vulnerable_classes.csv'}")


if __name__ == "__main__":
    main()
