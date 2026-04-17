import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid")

csv_path = "./log/sweep_20260416_104148.csv"
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

control = df[df["Model"] == "control"]
treatment = df[df["Model"] == "treatment"]

# Mean unweighted accuracy for control, mean weighted accuracy for treatment
control_acc = control["Uw Acc"].mean()
treatment_acc = treatment["W Acc"].mean()

labels = ["No Weights", "Survey Weights"]
values = [control_acc, treatment_acc]
palette = sns.color_palette("Reds", n_colors=4)
colors = [palette[1], palette[3]]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, values, color=colors, width=0.45, edgecolor="darkred", linewidth=0.8)

ax.set_ylabel("Mean Accuracy", fontsize=12)
ax.set_title("Use of Survey Weights in Binary Cross Entropy Loss\nMean Accuracy Averaged Over 27 Hyperparameter Configurations",
             fontsize=13, fontweight="bold")
ax.set_ylim(0, 0.75)
ax.tick_params(axis="x", labelsize=12)

for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

sns.despine(left=True)
plt.tight_layout()
os.makedirs("./figures", exist_ok=True)
plt.savefig("./figures/sweep_comparison.png", dpi=150)
print(f"Saved -> ./figures/sweep_comparison.png")
print(f"No Weights (control, unweighted acc): {control_acc:.4f}")
print(f"Survey Weights (treatment, weighted acc): {treatment_acc:.4f}")
