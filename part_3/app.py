"""FastAPI-сервис на готовой модели CatBoost и сохранённых признаках."""

import os
import pickle
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from db_config import post_catalog_query, postgres_engine
from part_3.ranking import CatalogRanker


class PostGet(BaseModel):
    id: int
    text: str
    topic: str | None


def load_model(model_path: str = "model.pkl"):
    if os.environ.get("IS_LMS", "0") == "1":
        model_path = os.environ["MODEL_PATH"]
    with open(model_path, "rb") as file:
        return pickle.load(file)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model(str(Path(__file__).with_name("model.pkl")))
    engine = postgres_engine()
    try:
        catalog_query = post_catalog_query(engine)
        with engine.connect() as conn:
            users = pd.read_sql(
                "SELECT user_id, gender, age, country, city, exp_group, "
                "os, source FROM public.user_data",
                conn,
            )
            posts = pd.read_sql(
                "SELECT * FROM public.andr_iv7_posts_info_features_dl", conn
            )
            texts = pd.read_sql(catalog_query, conn).set_index(
                "post_id", verify_integrity=True
            )
            missing = texts.index.difference(posts["post_id"])
            if len(missing):
                raise ValueError(
                    f"У {len(missing)} постов из каталога нет DL-признаков."
                )
            posts = posts[posts["post_id"].isin(texts.index)]
            if "train_likes" in posts:
                popular_ids = posts.sort_values(
                    ["train_likes", "post_id"],
                    ascending=[False, True],
                )["post_id"].tolist()
            else:
                # Совместимость с уже опубликованной таблицей признаков.
                popular_ids = pd.read_sql(
                    """
                    SELECT post_id
                    FROM public.feed_data
                    WHERE action = 'like'
                    GROUP BY post_id
                    ORDER BY count(*) DESC, post_id
                    """,
                    conn,
                )["post_id"].tolist()
    finally:
        engine.dispose()

    app.state.ranker = CatalogRanker(model, users, posts, popular_ids)
    app.state.texts = texts
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/post/recommendations/", response_model=list[PostGet])
def recommended_posts(
    user_id: int, dt: datetime, request: Request, limit: int = 10
) -> list[PostGet]:
    ids = request.app.state.ranker.recommend(user_id, dt, limit)
    rows = request.app.state.texts.loc[ids]
    return [
        PostGet(id=post_id, text=text, topic=topic)
        for post_id, text, topic in rows.itertuples()
    ]
