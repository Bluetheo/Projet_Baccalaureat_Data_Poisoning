import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on sauvegarde seulement les images
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


def _save(fig, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure sauvegardee : {save_path}")


def plot_confusion_matrices(results_df, save_path):
    """Une matrice de confusion par ligne de results_df (colonnes : model, confusion_matrix)."""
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
    _save(fig, save_path)


def plot_architecture(save_path):
    """Figure 1 : schéma de l'expérience."""
    etapes = ["Données\npropres", "Poisoning\n(P1 à P4)", "Entraînement\ndu modèle",
              "Détection\n(scores)", "Nettoyage\n(retrait de 10 %)", "Réentraînement\n+ test propre"]
    couleurs = ["#dbe9f6", "#f6d5d5", "#dbe9f6", "#e3f0d8", "#e3f0d8", "#dbe9f6"]
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.set_xlim(0, len(etapes) * 2.2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (texte, couleur) in enumerate(zip(etapes, couleurs)):
        x = i * 2.2 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.6), 1.8, 1.0, boxstyle="round,pad=0.05",
                                    facecolor=couleur, edgecolor="#2b5d8a"))
        ax.text(x + 0.9, 1.1, texte, ha="center", va="center", fontsize=10)
        if i < len(etapes) - 1:
            ax.annotate("", xy=(x + 2.13, 1.1), xytext=(x + 1.87, 1.1),
                        arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(len(etapes) * 1.1, 0.2, "Le jeu de test reste propre dans toutes les expériences",
            ha="center", fontsize=9, style="italic")
    _save(fig, save_path)


def plot_performance_vs_poison_rate(summary_df, save_path, metric="balanced_accuracy"):
    """Figure 2 : performance (moyenne +/- écart-type sur les seeds) selon le taux de poisoning."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for (poison_type, model), group in summary_df.groupby(["poison_type", "model"]):
        if poison_type == "P0":
            continue
        group = group.sort_values("poison_rate")
        ax.errorbar(group["poison_rate"] * 100, group[f"{metric}_mean"],
                    yerr=group[f"{metric}_std"], marker="o", label=f"{poison_type} - {model}")
    styles = {"logistic_regression": "--", "random_forest": ":"}
    base = summary_df[summary_df["poison_type"] == "P0"]
    for model, group in base.groupby("model"):
        ax.axhline(group[f"{metric}_mean"].iloc[0], linestyle=styles.get(model, "--"),
                   color="gray", alpha=0.7, label=f"Sans poison - {model}")
    ax.set_xlabel("Taux de poisoning (%)")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title("Performance en fonction du taux de poisoning")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _save(fig, save_path)


def plot_detector_comparison(df, save_path, title="Comparaison des détecteurs"):
    """Figure 3 : PR-AUC par détecteur et par type de poison (moyenne +/- écart-type sur les seeds)."""
    detectors = list(df["detector"].unique())
    types = sorted(df["poison_type"].unique())
    width = 0.8 / len(detectors)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, det in enumerate(detectors):
        means = [df[(df["detector"] == det) & (df["poison_type"] == t)]["pr_auc"].mean() for t in types]
        stds = [df[(df["detector"] == det) & (df["poison_type"] == t)]["pr_auc"].std() for t in types]
        ax.bar(np.arange(len(types)) + i * width, means, width, yerr=stds,
               align="edge", capsize=2, label=det)
    for j, t in enumerate(types):
        hasard = df[df["poison_type"] == t]["pr_auc_random"].mean()
        ax.hlines(hasard, j, j + 0.8, colors="black", linestyles="--",
                  label="hasard" if j == 0 else None)
    ax.set_xticks(np.arange(len(types)) + 0.4)
    ax.set_xticklabels(types)
    ax.set_ylabel("PR-AUC")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=6)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, save_path)


def plot_pr_curves(curves, save_path, rate_label="10 %"):
    """Figure 4 : courbes précision-rappel, un panneau par type de poison."""
    types = list(curves)
    fig, axes = plt.subplots(1, len(types), figsize=(4.5 * len(types), 4), sharey=True)
    if len(types) == 1:
        axes = [axes]
    for ax, t in zip(axes, types):
        for det, (precision, recall) in curves[t]["detectors"].items():
            ax.plot(recall, precision, label=det)
        ax.axhline(curves[t]["random"], color="black", linestyle="--", label="hasard")
        ax.set_title(f"{t} ({rate_label} de poison)")
        ax.set_xlabel("Recall")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Précision")
    axes[0].legend(fontsize=8)
    _save(fig, save_path)


def plot_score_distributions(dists, save_path):
    """Distribution des scores : lignes propres contre lignes poisonnées."""
    types = list(dists)
    detectors = list(dists[types[0]]["scores"])
    fig, axes = plt.subplots(len(types), len(detectors),
                             figsize=(3.2 * len(detectors), 2.6 * len(types)))
    for i, t in enumerate(types):
        is_p = np.asarray(dists[t]["is_poisoned"], dtype=bool)
        for j, det in enumerate(detectors):
            ax = axes[i][j]
            s = np.asarray(dists[t]["scores"][det], dtype=float)
            s = np.clip(s, None, np.percentile(s, 99.5))   # coupe les valeurs extrêmes pour la lisibilité
            bins = np.linspace(s.min(), s.max(), 40)
            ax.hist(s[~is_p], bins=bins, density=True, alpha=0.6, label="propres")
            ax.hist(s[is_p], bins=bins, density=True, alpha=0.6, label="poisonnées")
            if i == 0:
                ax.set_title(det, fontsize=10)
            if j == 0:
                ax.set_ylabel(t)
            ax.set_yticks([])
    axes[0][0].legend(fontsize=7)
    _save(fig, save_path)


def plot_mitigation(mit_df, save_path, model):
    """Figure 5 : Clean vs Poisoned vs Cleaned (+ contrôle : nettoyage sur données propres)."""
    sub = mit_df[mit_df["model"] == model]
    types = [t for t in ["P1", "P2", "P3", "P3_cat", "P4"] if t in set(sub["poison_type"])]
    metrics = [("f1", "F1"), ("roc_auc", "ROC-AUC")]
    scenarios = ["poisoned", "cleaned_cleanlab", "cleaned_zscore"]
    fig, axes = plt.subplots(len(metrics), len(types), figsize=(4 * len(types), 3.6 * len(metrics)))
    for r, (metric, nom) in enumerate(metrics):
        ref = sub[sub["poison_type"] == "P0"].groupby("scenario")[metric].mean()
        for c, t in enumerate(types):
            ax = axes[r][c]
            for scen in scenarios:
                g = (sub[(sub["poison_type"] == t) & (sub["scenario"] == scen)]
                     .groupby("poison_rate")[metric].agg(["mean", "std"]).reset_index())
                ax.errorbar(g["poison_rate"] * 100, g["mean"], yerr=g["std"], marker="o", label=scen)
            ax.axhline(ref["clean"], color="gray", linestyle="-", label="clean (référence)")
            ax.axhline(ref["clean_cleaned_cleanlab"], color="gray", linestyle="--",
                       label="clean + nettoyage cleanlab (contrôle)")
            ax.set_title(f"{t} - {nom}", fontsize=10)
            ax.set_xlabel("Taux de poisoning (%)")
            ax.grid(alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Impact de la mitigation - {model}")
    _save(fig, save_path)
