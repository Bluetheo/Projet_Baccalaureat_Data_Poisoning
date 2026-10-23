import ast
from pathlib import Path

import matplotlib.pyplot as plt


def plot_confusion_matrices(results_df, save_path):
    """Trace une matrice de confusion par ligne de results_df
    (colonnes attendues : 'model' et 'confusion_matrix')."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(results_df), figsize=(5 * len(results_df), 4))
    if len(results_df) == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, results_df.iterrows()):
        cm = row["confusion_matrix"]
        if isinstance(cm, str):
            cm = ast.literal_eval(cm)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["non", "oui"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["non", "oui"])
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        ax.set_title(row["model"])

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardee : {save_path}")


def plot_performance_vs_poison_rate(summary_df, save_path, metric="balanced_accuracy"):
    """Courbe de performance (moyenne +/- ecart-type) selon le taux de
    poisoning, une courbe par combinaison (poison_type, model)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for (poison_type, model), group in summary_df.groupby(["poison_type", "model"]):
        if poison_type == "P0":
            continue
        group = group.sort_values("poison_rate")
        ax.errorbar(
            group["poison_rate"] * 100,
            group[f"{metric}_mean"],
            yerr=group[f"{metric}_std"],
            marker="o",
            label=f"{poison_type} - {model}",
        )

    ax.set_xlabel("Taux de poisoning (%)")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title("Performance en fonction du taux de poisoning")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardee : {save_path}")