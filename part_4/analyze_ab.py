"""Анализ логов A/B-эксперимента. Запуск: python part_4/analyze_ab.py."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PART_DIR = Path(__file__).resolve().parent
DATA_DIR = PART_DIR / "data_4"
ASSETS_DIR = PART_DIR.parent / "assets"
GROUPS = ["control", "test"]
ALPHA = 0.05
WINDOW_SECONDS = 3600
BUCKET_COUNT = 100
BUCKET_SALT = "part4-hitrate"


def load_logs(data_dir):
    views = pd.read_csv(
        data_dir / "views.csv",
        usecols=["user_id", "exp_group", "recommendations", "timestamp"],
        dtype={
            "user_id": "int64",
            "timestamp": "int64",
            "exp_group": "string",
        },
    )
    likes = pd.read_csv(
        data_dir / "likes.csv",
        usecols=["user_id", "post_id", "timestamp"],
        dtype="int64",
    )
    if not views["exp_group"].isin(GROUPS).all():
        raise ValueError(
            "В журнале показов есть неизвестные или пропущенные группы."
        )
    return views, likes


def clean_experiment(views, likes):
    assignments = views[["user_id", "exp_group"]].drop_duplicates()
    overlap = assignments.loc[assignments["user_id"].duplicated(), "user_id"]
    users = assignments.loc[~assignments["user_id"].isin(overlap)].copy()
    counts = users["exp_group"].value_counts().reindex(GROUPS, fill_value=0)
    if counts.min() < 2:
        raise ValueError(
            "Для сравнения нужно не менее двух пользователей в каждой группе."
        )
    srm = stats.binomtest(int(counts["test"]), int(counts.sum()), p=0.5)
    clean_views = views.loc[views["user_id"].isin(users["user_id"])].copy()
    clean_views.insert(0, "view_id", np.arange(len(clean_views)))
    clean_likes = likes.loc[likes["user_id"].isin(users["user_id"])].copy()
    return clean_views, clean_likes, users, len(overlap), srm


def proportion_ztest(control, test):
    pooled = (control.sum() + test.sum()) / (len(control) + len(test))
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(control) + 1 / len(test)))
    z = (test.mean() - control.mean()) / se if se else 0.0
    return z, 2 * stats.norm.sf(abs(z))


def user_metrics(users, likes):
    counts = likes.groupby("user_id").size()
    metrics = users.join(counts.rename("likes_count"), on="user_id")
    metrics["likes_count"] = metrics["likes_count"].fillna(0).astype("int64")
    metrics["has_like"] = metrics["likes_count"].gt(0)
    control, test = (
        metrics.loc[metrics["exp_group"].eq(group)] for group in GROUPS
    )
    conversion = proportion_ztest(control["has_like"], test["has_like"])
    likes_test = stats.mannwhitneyu(
        test["likes_count"], control["likes_count"], alternative="two-sided"
    )
    return metrics, conversion, likes_test


def match_likes(views, likes):
    """Один лайк может засчитываться всем показам, удовлетворяющим условиям."""
    shown = (
        views[["view_id", "user_id", "timestamp"]]
        .assign(post_id=views["recommendations"].str.findall(r"\d+"))
        .explode("post_id", ignore_index=True)
    )
    shown = shown.dropna(subset=["post_id"]).drop_duplicates(
        ["view_id", "post_id"]
    )
    shown["post_id"] = shown["post_id"].astype("int64")
    pairs = shown.merge(
        likes.drop_duplicates().rename(
            columns={"timestamp": "like_timestamp"}
        ),
        on=["user_id", "post_id"],
    )
    in_window = (pairs["like_timestamp"] - pairs["timestamp"]).between(
        0, WINDOW_SECONDS
    )
    counts = pairs.loc[in_window].groupby("view_id").size()
    metrics = views[["view_id", "user_id", "exp_group"]].join(
        counts.rename("likes_per_view"), on="view_id"
    )
    metrics["likes_per_view"] = (
        metrics["likes_per_view"].fillna(0).astype("int64")
    )
    metrics["has_hit"] = metrics["likes_per_view"].gt(0)
    return metrics


def bucket_for_user(user_id):
    digest = hashlib.md5(f"{BUCKET_SALT}:{user_id}".encode()).hexdigest()
    return int(digest, 16) % BUCKET_COUNT


def bucket_hitrate(per_view):
    users = per_view["user_id"].drop_duplicates()
    bucket_by_user = users.map(bucket_for_user).set_axis(users)
    buckets = (
        per_view.assign(bucket_id=per_view["user_id"].map(bucket_by_user))
        .groupby(["exp_group", "bucket_id"])["has_hit"]
        .mean()
        .unstack("exp_group")
        .reindex(columns=GROUPS)
    )
    control, test = (buckets[group].dropna() for group in GROUPS)
    if min(len(control), len(test)) < 2:
        raise ValueError(
            "Тест Уэлча требует хотя бы два непустых бакета в каждой группе."
        )
    result = stats.ttest_ind(test, control, equal_var=False)
    return buckets, result


def user_hitrate(per_view):
    """Доля пользователей с хотя бы одним попаданием за эксперимент."""
    hits = per_view.groupby(["exp_group", "user_id"])["has_hit"].any()
    control, test = (hits.loc[group] for group in GROUPS)
    return control.mean(), test.mean(), proportion_ztest(control, test)


def print_report(
    overlap, srm, users, conversion, likes_test, views, buckets, hitrate_test
):
    user_summary = (
        users.groupby("exp_group")
        .agg(
            users=("user_id", "size"),
            liked=("has_like", "sum"),
            conversion=("has_like", "mean"),
            mean_likes=("likes_count", "mean"),
            median_likes=("likes_count", "median"),
        )
        .reindex(GROUPS)
    )
    view_summary = (
        views.groupby("exp_group")
        .agg(
            views=("view_id", "size"),
            hits=("has_hit", "sum"),
            hitrate=("has_hit", "mean"),
        )
        .reindex(GROUPS)
    )
    print(f"Исключено пользователей из обеих групп: {overlap:,}")
    for group in GROUPS:
        user = user_summary.loc[group]
        view = view_summary.loc[group]
        print(
            f"{group}: {user.users:,.0f} пользователей "
            f"({user.users / len(users):.3%}), "
            f"{user.liked:,.0f} лайкнувших ({user.conversion:.3%}), "
            f"{user.mean_likes:.4f} лайка на пользователя "
            f"(медиана {user.median_likes:g}), "
            f"{view.hits:,.0f} / {view.views:,.0f} показов с попаданием "
            f"({view.hitrate:.3%}), "
            f"непустых бакетов {buckets[group].count()}"
        )
    srm_label = "обнаружен" if srm.pvalue < ALPHA else "не обнаружен"
    print(
        f"SRM, двусторонний биномиальный тест: p={srm.pvalue:.6g}, "
        f"дисбаланс {srm_label}."
    )
    print(f"Доля лайкнувших: {users['has_like'].mean():.3%}")
    print(f"Hitrate по показам: {views['has_hit'].mean():.3%}")

    conversion_change = user_summary["conversion"].diff().iloc[-1]
    likes_change = user_summary["mean_likes"].diff().iloc[-1]
    hitrate_change = view_summary["hitrate"].diff().iloc[-1]
    interval = hitrate_test.confidence_interval(confidence_level=1 - ALPHA)
    print(
        f"Доля лайкнувших: {100 * conversion_change:+.3f} п.п., "
        f"z={conversion[0]:.4f}, p={conversion[1]:.6g}"
    )
    print(
        f"Лайков на пользователя: {likes_change:+.4f} в среднем, "
        f"U={likes_test.statistic:,.1f}, p={likes_test.pvalue:.6g}"
    )
    print(
        f"Hitrate: {100 * hitrate_change:+.3f} п.п., "
        f"t Уэлча={hitrate_test.statistic:.4f}, p={hitrate_test.pvalue:.6g}"
    )
    print(
        f"Средние по бакетам: control {buckets['control'].mean():.3%}, "
        f"test {buckets['test'].mean():.3%}; "
        f"95% ДИ разницы средних бакетов "
        f"[{100 * interval.low:+.3f}, {100 * interval.high:+.3f}] п.п."
    )
    control, test, (z, pvalue) = user_hitrate(views)
    print(
        f"Hitrate по пользователям (дополнительная метрика): "
        f"control {control:.3%}, test {test:.3%}, "
        f"{100 * (test - control):+.3f} п.п., z={z:.4f}, p={pvalue:.6g}"
    )
    print(
        f"При α={ALPHA:g} значимы изменения метрик с p < {ALPHA:g} "
        "(двусторонние проверки)."
    )
    if srm.pvalue < ALPHA:
        print("Решение о раскатке отложить до выяснения причины SRM.")
    elif (
        hitrate_change > 0
        and hitrate_test.statistic > 0
        and hitrate_test.pvalue < ALPHA
    ):
        print(
            "Гипотеза о росте онлайн Hitrate подтверждена. По данным "
            "эксперимента рекомендуется раскатка на 100%."
        )
    else:
        print(
            "Эксперимент не подтвердил рост онлайн Hitrate. Оснований для "
            "раскатки по этой метрике нет."
        )


def save_plots(users, views, buckets, assets_dir):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    assets_dir.mkdir(parents=True, exist_ok=True)
    colors = {"control": "#486ba3", "test": "#da7842"}
    files = []

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bins = np.arange(int(users["likes_count"].max()) + 2) - 0.5
    for group in GROUPS:
        values = users.loc[users["exp_group"].eq(group), "likes_count"]
        ax.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            linewidth=2,
            label=group,
            color=colors[group],
            log=True,
        )
    ax.set(
        title="Распределение лайков на пользователя",
        xlabel="Лайков на пользователя",
        ylabel="Доля пользователей",
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{100 * value:g}%")
    )
    ax.legend()
    files.append((fig, "ab_likes_per_user.png"))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    metrics = [
        (users.groupby("exp_group")["has_like"].mean(), "Доля лайкнувших"),
        (
            views.groupby("exp_group")["has_hit"].mean(),
            "Онлайн Hitrate по показам",
        ),
    ]
    for ax, (values, title) in zip(axes, metrics):
        values = values.reindex(GROUPS)
        bars = ax.bar(GROUPS, values, color=list(colors.values()), width=0.55)
        ax.bar_label(
            bars, labels=[f"{value:.2%}" for value in values], padding=4
        )
        ax.set(title=title, ylim=(0, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    files.append((fig, "ab_group_metrics.png"))

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    edges = np.histogram_bin_edges(buckets.stack(), bins=16)
    for group in GROUPS:
        ax.hist(
            buckets[group].dropna(),
            bins=edges,
            histtype="step",
            linewidth=2,
            label=group,
            color=colors[group],
        )
    ax.set(
        title="Распределение Hitrate по бакетам",
        xlabel="Hitrate бакета",
        ylabel="Число бакетов",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    files.append((fig, "ab_bucket_hitrate.png"))

    for fig, filename in files:
        fig.savefig(assets_dir / filename, dpi=160)
        plt.close(fig)
    return [assets_dir / filename for _, filename in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    views, likes = load_logs(args.data_dir)
    views, likes, assignments, overlap, srm = clean_experiment(views, likes)
    users, conversion, likes_test = user_metrics(assignments, likes)
    per_view = match_likes(views, likes)
    buckets, hitrate_test = bucket_hitrate(per_view)
    print_report(
        overlap,
        srm,
        users,
        conversion,
        likes_test,
        per_view,
        buckets,
        hitrate_test,
    )
    for path in save_plots(users, per_view, buckets, args.assets_dir):
        print(path)


if __name__ == "__main__":
    main()
