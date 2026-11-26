"""Сервис рекомендаций с детерминированным A/B-сплитованием."""

import hashlib
import os
import pickle
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from loguru import logger
from sqlalchemy import text

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from db_config import post_catalog_query, postgres_engine
from part_2.ranking import CatalogRanker as ControlRanker
from part_3.ranking import CatalogRanker as TestRanker
from part_4.schema import PostGet, Response

SALT = "my_salt"
SPLIT_RATIO = 0.5


def get_exp_group(user_id: int) -> str:
    digest = hashlib.md5(f"{user_id}{SALT}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return "control" if bucket < 100 * SPLIT_RATIO else "test"


def load_model(model_version: str = "default"):
    filename = f"model_{model_version}.pkl"
    is_lms = os.environ.get("IS_LMS") == "1"
    models_dir = (
        Path(os.environ.get("MODELS_DIR", ".")) if is_lms else Path.cwd()
    )
    path = models_dir / filename
    if not path.is_file() and not is_lms:
        path = Path(__file__).with_name(filename)
    logger.info("Загрузка модели {} из {}", model_version, path)
    with path.open("rb") as file:
        return pickle.load(file)


def load_liked_posts(conn):
    query = text("""
        SELECT user_id, array_agg(DISTINCT post_id) AS post_ids
        FROM public.feed_data
        WHERE action = 'like'
        GROUP BY user_id
    """)
    with conn.execution_options(yield_per=2000).execute(query) as rows:
        return {
            user_id: np.asarray(post_ids, dtype=np.int64)
            for user_id, post_ids in rows
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_control = load_model("control")
    model_test = load_model("test")
    model_control.get_booster().set_param({"nthread": 1})

    engine = postgres_engine()
    try:
        catalog_query = post_catalog_query(engine)
        with engine.connect() as conn:
            catalog = pd.read_sql(catalog_query, conn).set_index(
                "post_id", verify_integrity=True
            )
            control_users = pd.read_sql(
                "SELECT * FROM public.andr_iv7_user_features", conn
            )
            control_posts = pd.read_sql(
                "SELECT * FROM public.andr_iv7_post_features", conn
            )
            # Исторический exp_group входит в контракт CatBoost.
            test_users = pd.read_sql(
                "SELECT user_id, gender, age, country, city, exp_group, "
                "os, source FROM public.user_data",
                conn,
            )
            test_posts = pd.read_sql(
                "SELECT * FROM public.andr_iv7_posts_info_features_dl", conn
            )
            liked_posts = load_liked_posts(conn)
    finally:
        engine.dispose()

    for group, posts in (("control", control_posts), ("test", test_posts)):
        missing = catalog.index.difference(posts["post_id"])
        if len(missing):
            raise ValueError(
                f"У {len(missing)} постов отсутствуют признаки для {group}."
            )

    app.state.catalog = catalog
    app.state.liked_posts = liked_posts
    app.state.control_ranker = ControlRanker(
        model_control,
        control_users,
        control_posts[control_posts["post_id"].isin(catalog.index)],
    )
    test_posts = test_posts[test_posts["post_id"].isin(catalog.index)]
    if "topic" not in test_posts:
        test_posts = test_posts.join(catalog["topic"], on="post_id")
    if "train_likes" in test_posts:
        popular_ids = test_posts.sort_values(
            ["train_likes", "post_id"], ascending=[False, True]
        )["post_id"]
    else:
        liked_ids = (
            np.concatenate(list(liked_posts.values()))
            if liked_posts
            else np.empty(0, dtype=np.int64)
        )
        positions = catalog.index.get_indexer(liked_ids)
        counts = pd.Series(
            np.bincount(positions + 1, minlength=len(catalog) + 1)[1:],
            index=catalog.index,
        )
        popular_ids = (
            counts.sort_index()
            .sort_values(ascending=False, kind="stable")
            .index
        )
    app.state.test_ranker = TestRanker(
        model_test, test_users, test_posts, popular_ids
    )
    yield


app = FastAPI(lifespan=lifespan)


def recommend_control(
    state, user_id: int, dt: datetime, limit: int
) -> list[int]:
    return state.control_ranker.recommend(
        user_id, dt, limit, excluded_posts=state.liked_posts.get(user_id, ())
    )


def recommend_test(state, user_id: int, dt: datetime, limit: int) -> list[int]:
    return state.test_ranker.recommend(
        user_id, dt, limit, excluded_posts=state.liked_posts.get(user_id, ())
    )


@app.get("/post/recommendations/", response_model=Response)
def recommended_posts(
    user_id: int, dt: datetime, request: Request, limit: int = 10
) -> Response:
    exp_group = get_exp_group(user_id)
    logger.info("user_id={} exp_group={}", user_id, exp_group)
    state = request.app.state
    if exp_group == "control":
        ids = recommend_control(state, user_id, dt, limit)
    elif exp_group == "test":
        ids = recommend_test(state, user_id, dt, limit)
    else:
        raise ValueError(f"Неизвестная группа эксперимента: {exp_group}")

    rows = state.catalog.loc[ids, ["text", "topic"]].dropna()
    return Response(
        exp_group=exp_group,
        recommendations=[
            PostGet(id=post_id, text=post_text, topic=topic)
            for post_id, post_text, topic in rows.itertuples()
        ],
    )
