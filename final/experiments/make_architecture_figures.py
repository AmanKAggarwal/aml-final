"""Architecture figures for the report (HINT-style panels).

Writes figures/arch_model_B.{png,pdf} (Jacob's frozen-embedding ensemble) and
figures/arch_finetune_final.{png,pdf} (fine-tuned BiomedBERT and the final blend).
Run from final/:  python3 experiments/make_architecture_figures.py
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

C = dict(text="#E8EEF7", emb="#E3F1EA", tree="#EEEEEE", mlp="#DDF0EC", ft="#FBE5DC",
         lr="#ECEAFB", blend="#FFF4D6", panel="#F7F7F7", edge="#444444")


def panel(ax, x0, x1, title):
    ax.add_patch(Rectangle((x0, 1), x1 - x0, 34, fc=C["panel"], ec=C["edge"], lw=1.2))
    ax.text((x0 + x1) / 2, 37.3, title, ha="center", va="center", fontsize=12, weight="bold")


def box(ax, x, y, w, h, title, sub=None, fc="white", fs=9, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.6", fc=fc,
                                ec=C["edge"], lw=0.9, ls="--" if dashed else "-"))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs - 1.5, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold")


def arrow(ax, a, b, rad=0.0, lw=1.0, color="#444444"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def big_arrow(ax, x, y):
    ax.add_patch(FancyArrowPatch((x, y), (x + 2.4, y), arrowstyle="simple,head_width=1.2,head_length=0.8,tail_width=0.5",
                                 mutation_scale=10, fc="#9A9A9A", ec="#555555", lw=0.6))


def vector(ax, x, y, n=6, w=1.1, h=0.85, fc="white", label=None):
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * h), w, h, fc=fc, ec=C["edge"], lw=0.6))
    if label:
        ax.text(x + w / 2, y - 0.9, label, ha="center", va="center", fontsize=8.5)


def chip(ax, x, y, text, fc=C["blend"]):
    ax.add_patch(FancyBboxPatch((x, y), 3.4, 2.0, boxstyle="round,pad=0.02,rounding_size=0.4", fc=fc,
                                ec=C["edge"], lw=0.8))
    ax.text(x + 1.7, y + 1.0, text, ha="center", va="center", fontsize=9, weight="bold")


def new_fig():
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 39); ax.axis("off")
    return fig, ax


def blend_node(ax, x, y):
    ax.add_patch(Circle((x, y), 1.5, fc="white", ec=C["edge"], lw=1))
    ax.text(x, y, r"$\Sigma$", ha="center", va="center", fontsize=12)


def output(ax, x, y, label):
    ax.add_patch(Circle((x, y), 1.4, fc="white", ec=C["edge"], lw=1))
    ax.text(x, y, r"$\sigma$", ha="center", va="center", fontsize=11)
    box(ax, x + 2.6, y - 2.2, 7.8, 4.4, label, fc=C["blend"], fs=9)
    arrow(ax, (x + 1.4, y), (x + 2.6, y))


# --------------------------------------------------------------------------- Model B
fig, ax = new_fig()
panel(ax, 1, 19, "Trial inputs")
panel(ax, 22, 48, "Representations")
panel(ax, 51, 76, "Base models (fit on fitting rows)")
panel(ax, 79, 99, "Logit blend")
for x in (19.3, 48.3, 76.3):
    big_arrow(ax, x, 18)

fields = [("Inclusion criteria", "one item per line"), ("Exclusion criteria", "one item per line"),
          ("Disease names", "+ ICD-10 codes"), ("Drug names", "SMILES not used"), ("Phase, phase detail", "+ 6 count features")]
for i, (t, s) in enumerate(fields):
    box(ax, 2.5, 28 - i * 6, 15, 4.6, t, s, fc=C["text"])

# PubMedBERT block
box(ax, 23.5, 17.5, 23, 16, "", fc=C["emb"])
ax.text(35, 31.6, "PubMedBERT sentence encoder", ha="center", fontsize=9.5, weight="bold")
ax.text(35, 30.0, "frozen; items encoded, then averaged", ha="center", fontsize=8, color="#333333")
for k, lab in enumerate([r"$h_{inc}$", r"$h_{exc}$", r"$h_{dis}$", r"$h_{drug}$"]):
    vector(ax, 26 + k * 5.2, 21.2, n=7, fc="white", label=lab)
ax.text(35, 18.5, r"4 $\times$ 768 = 3,072 dims, standardized", ha="center", fontsize=8.5)
box(ax, 23.5, 9.5, 23, 6, "TF-IDF on pooled text", "word 1-2 grams, min_df 2, sublinear", fc=C["text"])
box(ax, 23.5, 2.5, 23, 5.5, "Phase one-hot + counts", "criteria length, lines, #drugs, #diseases", fc=C["text"])

# Base models
box(ax, 52.5, 26.5, 22, 7, "Logistic regression", "C = 2; TF-IDF + phase one-hot", fc=C["lr"])
box(ax, 52.5, 14.5, 22, 9.5, "", fc=C["tree"])
ax.text(63.5, 22.3, "Embedding-augmented trees", ha="center", va="center", fontsize=9, weight="bold")
ax.text(63.5, 20.3, "HistGradientBoosting, 5 seeds", ha="center", fontsize=8)
ax.text(63.5, 18.6, "SVD-100(TF-IDF) + counts + phase", ha="center", fontsize=8)
ax.text(63.5, 16.6, "+ PCA-32(embeddings)", ha="center", fontsize=8, weight="bold", color="#0F6E56")
box(ax, 52.5, 2.5, 22, 9.5, "", fc=C["mlp"])
ax.text(63.5, 10.4, "Embedding MLP", ha="center", va="center", fontsize=9, weight="bold")
ax.text(63.5, 8.2, r"3,072 + phase $\rightarrow$ 256 (GELU, dropout) $\rightarrow$ 1", ha="center", fontsize=7.8)
ax.text(63.5, 6.2, "PyTorch, 5 seeds; early stopping on a", ha="center", fontsize=7.8)
ax.text(63.5, 4.6, "grouped 10% split of fitting rows", ha="center", fontsize=7.8)

arrow(ax, (46.5, 12.5), (52.5, 29.5), rad=-0.15)    # tfidf -> LR
arrow(ax, (46.5, 12.0), (52.5, 18.0), rad=-0.1)     # tfidf -> trees
arrow(ax, (46.5, 5.2), (52.5, 16.0), rad=-0.15)     # counts -> trees
arrow(ax, (46.5, 22.0), (52.5, 21.5), rad=0.0)      # emb -> trees (PCA)
arrow(ax, (46.5, 19.5), (52.5, 8.0), rad=0.15)      # emb -> MLP

# Blend
ys = [27.5, 19.2, 7.2]
labels = [r"$z_{LR}$", r"$z_{trees}$", r"$z_{MLP}$"]
weights = ["0.56", "0.24", "0.20"]
for y, l, w in zip(ys, labels, weights):
    arrow(ax, (74.5, y), (80.5, y))
    ax.text(82.2, y + 1.6, l, ha="center", fontsize=10)
    chip(ax, 80.6, y - 1.0, w)
    arrow(ax, (84.0, y), (87.2, 19.2), rad=0.0)
blend_node(ax, 88.7, 19.2)
ax.add_patch(Circle((88.7, 12.5), 1.4, fc="white", ec=C["edge"], lw=1))
ax.text(88.7, 12.5, r"$\sigma$", ha="center", va="center", fontsize=11)
arrow(ax, (88.7, 17.7), (88.7, 13.9))
box(ax, 84.8, 3.2, 7.8, 4.4, "P(success)", fc=C["blend"])
arrow(ax, (88.7, 11.1), (88.7, 7.6))
ax.text(89, 34.0, r"$z_B = 0.8\,z_A + 0.2\,z_{MLP}$", ha="center", fontsize=9)
ax.text(89, 32.4, r"$z_A = 0.7\,z_{LR} + 0.3\,z_{trees}$", ha="center", fontsize=9)
ax.text(95.6, 19.2, "average\nin logit\nspace", ha="center", va="center", fontsize=7.5, color="#555555")
fig.savefig("figures/arch_model_B.png", dpi=220, bbox_inches="tight")
fig.savefig("figures/arch_model_B.pdf", bbox_inches="tight")

# --------------------------------------------------------------- Fine-tuned + final
fig, ax = new_fig()
panel(ax, 1, 27, "Input sequence (512 tokens)")
panel(ax, 30, 54, "BiomedBERT, fine-tuned end to end")
panel(ax, 57, 77, "Training and selection")
panel(ax, 80, 99, "Final model")
for x in (27.3, 54.3, 77.3):
    big_arrow(ax, x, 18)

box(ax, 2.5, 28, 23, 5, "Header (up to 64 tokens)", "phase detail, disease names, drug names", fc=C["text"])
box(ax, 2.5, 21.5, 23, 5, "Inclusion criteria", "at least 224 tokens kept", fc=C["text"])
box(ax, 2.5, 15, 23, 5, "Exclusion criteria", "remaining budget", fc=C["text"])
# token strip
segs = [("[CLS]", 2.2, "#D3D1C7"), ("header", 4.3, C["blend"]), ("inclusion", 8.0, C["lr"]), ("[SEP]", 2.2, "#D3D1C7"),
        ("exclusion", 4.6, C["ft"]), ("[SEP]", 2.2, "#D3D1C7")]
x = 2.3
for name, w, fc in segs:
    ax.add_patch(Rectangle((x, 8.3), w, 3.2, fc=fc, ec=C["edge"], lw=0.7))
    ax.text(x + w / 2, 9.9, name, ha="center", va="center", fontsize=7.2)
    x += w
ax.text(14, 6.4, "WordPiece tokens, max length 512", ha="center", fontsize=8.5)
ax.text(14, 4.6, "34% of trials had criteria truncated", ha="center", fontsize=8.5, color="#993C1D")
ax.text(14, 2.8, "SMILES and embeddings not used", ha="center", fontsize=8, color="#555555")
for yy in (28, 21.5, 15):
    pass
arrow(ax, (14, 15.0), (14, 11.6))

# Transformer stack
for i in range(6):
    yy = 6.5 + i * 3.4
    ax.add_patch(FancyBboxPatch((33, yy), 18, 2.5, boxstyle="round,pad=0.02,rounding_size=0.4",
                                fc=C["ft"], ec=C["edge"], lw=0.8))
    lab = ["layer 1", "layer 2", "layer 3", "...", "layer 11", "layer 12"][i]
    ax.text(42, yy + 1.25, f"Transformer {lab}" if lab != "..." else "...", ha="center", va="center", fontsize=8)
ax.text(42, 4.6, "110M parameters, all updated", ha="center", fontsize=8.5, weight="bold", color="#993C1D")
ax.text(42, 2.9, "pretrained on PubMed abstracts + full text", ha="center", fontsize=7.8, color="#555555")
# CLS vector and head
vector(ax, 34.5, 29.8, n=1, w=7, h=1.4, fc="white")
ax.text(38, 32.3, r"[CLS] $h \in \mathbb{R}^{768}$", ha="center", fontsize=8.5)
box(ax, 44, 29.6, 8.5, 2.6, "Linear head", fc="white", fs=8.5)
arrow(ax, (41.5, 30.5), (44, 30.9))
ax.text(48.3, 33.3, r"$\rightarrow z_{FT}$", ha="center", fontsize=10)
arrow(ax, (42, 26.2), (38, 29.7))

# Training panel
steps = [("Training", "3 epochs, AdamW, lr 2e-5\nwarmup 10%, batch 16, Colab T4"),
         ("Checkpoint selection", "best log loss on a grouped 10%\nholdout of fitting rows"),
         ("Temperature scaling", r"$z_{FT} \leftarrow z_{FT}/T$" "\nT fit on holdout (1.05-1.59)"),
         ("3 seeds", "averaged in logit space")]
for i, (t, s) in enumerate(steps):
    yy = 27.5 - i * 7.6
    box(ax, 58.3, yy, 17.4, 6.2, t, s, fc="white", fs=8.8)
    if i:
        arrow(ax, (67, yy + 7.6), (67, yy + 6.2))

# Final blend
box(ax, 81, 25, 8.4, 7.5, "Model B", "frozen emb.", fc=C["emb"])
box(ax, 90, 25, 8.4, 7.5, "Fine-tuned", "BiomedBERT", fc=C["ft"])
chip(ax, 83.5, 17.5, "0.8")
chip(ax, 92.5, 17.5, "0.2")
arrow(ax, (85.2, 25), (85.2, 19.5)); ax.text(86.0, 22.2, r"$z_B$", fontsize=10, va="center")
arrow(ax, (94.2, 25), (94.2, 19.5)); ax.text(95.0, 22.2, r"$z_{FT}$", fontsize=10, va="center")
blend_node(ax, 89.7, 12.5)
arrow(ax, (85.2, 17.5), (88.4, 13.4)); arrow(ax, (94.2, 17.5), (91.0, 13.4))
ax.add_patch(Circle((89.7, 7.6), 1.4, fc="white", ec=C["edge"], lw=1))
ax.text(89.7, 7.6, r"$\sigma$", ha="center", va="center", fontsize=11)
arrow(ax, (89.7, 11.0), (89.7, 9.0))
ax.text(89.7, 3.6, r"$p = \sigma(0.8\,z_B + 0.2\,z_{FT})$", ha="center", fontsize=9.5, weight="bold")
ax.text(89.7, 34.0, "weights chosen on the forward split", ha="center", fontsize=7.8, color="#555555")
fig.savefig("figures/arch_finetune_final.png", dpi=220, bbox_inches="tight")
fig.savefig("figures/arch_finetune_final.pdf", bbox_inches="tight")
print("saved figures/arch_model_B.* and figures/arch_finetune_final.*")
