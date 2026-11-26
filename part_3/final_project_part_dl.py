"""Офлайн-подготовка DL-признаков, обучение и оценка в Colab с GPU."""

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_evaluation import full_catalog_hitrate
from db_config import post_catalog_query, postgres_engine
from part_3.ranking import (
    CATEGORY_COLUMNS,
    DISTANCE_COLUMNS,
    FEATURE_COLUMNS,
    USER_COLUMNS,
    CatalogRanker,
    encode_categories,
)


def embed_posts(texts, batch_size):
    import torch
    from transformers import AutoTokenizer, DistilBertModel

    checkpoint = "distilbert-base-cased"
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    encoder = DistilBertModel.from_pretrained(checkpoint).to(device).eval()
    vectors = np.empty((len(texts), encoder.config.dim), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts.iloc[start : start + batch_size].fillna("").tolist(),
                padding=True,
                truncation=True,
                max_length=512,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(device)
            cls_vectors = encoder(**batch).last_hidden_state[:, 0, :]
            vectors[start : start + len(cls_vectors)] = (
                cls_vectors.cpu().numpy()
            )
    return vectors


def post_features(catalog, batch_size):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    embeddings = embed_posts(catalog["text"], batch_size)
    reduced = PCA(n_components=50, random_state=0).fit_transform(embeddings)
    del embeddings
    clusters = KMeans(
        n_clusters=len(DISTANCE_COLUMNS), n_init=10, random_state=0
    ).fit(reduced)
    posts = catalog[["post_id", "topic"]].reset_index(drop=True)
    distances = pd.DataFrame(
        clusters.transform(reduced), columns=DISTANCE_COLUMNS, dtype="float32"
    )
    return pd.concat(
        [posts.assign(TextCluster=clusters.labels_), distances], axis=1
    )


def load_data(engine, test_from, test_until, train_limit):
    from sqlalchemy import text

    catalog_query = post_catalog_query(engine)
    user_columns = ", ".join(USER_COLUMNS)
    events = """
        SELECT timestamp, user_id, post_id, target
        FROM public.feed_data
        WHERE action = 'view' AND target IN (0, 1)
    """
    with engine.connect() as conn:
        catalog = pd.read_sql(catalog_query + " ORDER BY post_id", conn)
        users = pd.read_sql(
            f"SELECT user_id, {user_columns} FROM public.user_data", conn
        )
        train = pd.read_sql(
            text(
                events
                + """
                AND timestamp < :test_from
                ORDER BY timestamp DESC, user_id, post_id, target
                LIMIT :train_limit
            """
            ),
            conn,
            params={"test_from": test_from, "train_limit": train_limit},
        )
        test = pd.read_sql(
            text(
                events
                + " AND timestamp >= :test_from AND timestamp < :test_until"
            ),
            conn,
            params={"test_from": test_from, "test_until": test_until},
        )
        likes = pd.read_sql(
            text("""
                SELECT post_id, count(*) AS train_likes
                FROM public.feed_data
                WHERE action = 'like'
                    AND timestamp >= :train_from AND timestamp < :test_from
                GROUP BY post_id
            """),
            conn,
            params={
                "train_from": train["timestamp"].min()
                if len(train)
                else test_from,
                "test_from": test_from,
            },
        )
    return catalog, users, train, test, likes


def train_model(events, users, posts):
    from catboost import CatBoostClassifier

    training = events.merge(users, on="user_id", validate="many_to_one").merge(
        posts.drop(columns="train_likes"), on="post_id", validate="many_to_one"
    )
    timestamps = training.pop("timestamp")
    training["hour"] = timestamps.dt.hour
    training["month"] = timestamps.dt.month
    target = training.pop("target")
    features = encode_categories(
        training.loc[:, FEATURE_COLUMNS], CATEGORY_COLUMNS
    )
    for column in CATEGORY_COLUMNS:
        features[column] = features[column].astype("category")
    model = CatBoostClassifier(
        iterations=200,
        learning_rate=1,
        depth=2,
        random_seed=12345612,
        task_type="GPU",
        loss_function="Logloss",
    )
    model.fit(features, target, cat_features=CATEGORY_COLUMNS)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-from", type=datetime.fromisoformat, required=True
    )
    parser.add_argument(
        "--test-until", type=datetime.fromisoformat, required=True
    )
    parser.add_argument("--train-limit", type=int, default=9_000_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--publish-features", action="store_true")
    args = parser.parse_args()
    if (
        args.test_from >= args.test_until
        or min(args.train_limit, args.batch_size) <= 0
    ):
        parser.error(
            "Задайте возрастающие границы теста и положительные размеры "
            "выборки и батча."
        )

    import torch

    if not torch.cuda.is_available():
        parser.error(
            "Для обучения и генерации эмбеддингов включите GPU в Google Colab."
        )

    engine = postgres_engine()
    try:
        catalog, users, train, test, likes = load_data(
            engine,
            args.test_from,
            args.test_until,
            args.train_limit,
        )
        if train["target"].nunique() != 2 or test.empty:
            parser.error(
                "В обучении нужны оба класса, в тестовом окне нужны просмотры."
            )
        posts = post_features(catalog, args.batch_size)
        del catalog
        posts["train_likes"] = (
            posts["post_id"]
            .map(likes.set_index("post_id")["train_likes"])
            .fillna(0)
            .astype(int)
        )
        popular = posts.sort_values(
            ["train_likes", "post_id"], ascending=[False, True]
        )
        model = train_model(train, users, posts)
        del train
        ranker = CatalogRanker(model, users, posts, popular["post_id"])
        hitrate, n_users = full_catalog_hitrate(test, ranker.recommend)
        print(
            f"HitRate@5 по полному каталогу: {hitrate:.4f} "
            f"({n_users} пользователей, {len(posts)} постов)"
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "model.pkl").open("wb") as file:
            pickle.dump(model, file)
        posts.to_csv(args.output_dir / "post_features.csv", index=False)
        if args.publish_features:
            with engine.begin() as conn:
                posts.to_sql(
                    "andr_iv7_posts_info_features_dl",
                    conn,
                    schema="public",
                    if_exists="replace",
                    index=False,
                    method="multi",
                    chunksize=1000,
                )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
