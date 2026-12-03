import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = "data/teen_mental_health.csv"
ARTIFACTS_DIR = "artifacts"


def generate_descriptive_stats(df: pd.DataFrame) -> None:
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.drop(
        "depression_label"
    )

    stats_df = pd.DataFrame(
        {
            "Mean": df[num_cols].mean(),
            "Median": df[num_cols].median(),
            "Mode": df[num_cols].mode().iloc[0],  # Pick first mode if multiple exist
            "Std_Dev": df[num_cols].std(),
            "Min": df[num_cols].min(),
            "Max": df[num_cols].max(),
        }
    ).round(2)

    output_path = os.path.join(ARTIFACTS_DIR, "descriptive_stats.csv")
    stats_df.to_csv(output_path)


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df["depression_label"].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    bars = plt.bar(
        ["Safe (0)", "Depressed (1)"],
        counts.values,
        color=["#2ecc71", "#e74c3c"],
        width=0.5,
    )
    plt.title("Class Distribution (depression_label)", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Teenagers")
    plt.ylim(0, max(counts.values) * 1.15)  # Extra headroom so bar labels don't clip

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 20,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "1_class_distribution.png"), dpi=300)
    plt.close()


def plot_key_features(df: pd.DataFrame) -> None:
    top_features = [
        "sleep_hours",
        "anxiety_level",
        "stress_level",
        "daily_social_media_hours",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, col in zip(axes.flatten(), top_features):
        safe_group = df[df["depression_label"] == 0][col]
        depressed_group = df[df["depression_label"] == 1][col]

        box = ax.boxplot([safe_group, depressed_group], patch_artist=True)
        box["boxes"][0].set_facecolor("#2ecc71")
        box["boxes"][1].set_facecolor("#e74c3c")
        ax.set_xticklabels(["Safe (0)", "Depressed (1)"])
        ax.set_title(f"{col} by Class", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "2_key_features_boxplot.png"), dpi=300)
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 8))
    corr = df.select_dtypes(include=["int64", "float64"]).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "3_correlation_heatmap.png"), dpi=300)
    plt.close()


def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    dataset = pd.read_csv(DATA_PATH)

    generate_descriptive_stats(dataset)
    plot_class_distribution(dataset)
    plot_key_features(dataset)
    plot_correlation_matrix(dataset)
    print("EDA completed. Files saved to:", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
