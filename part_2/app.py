"""FastAPI-сервис рекомендаций на XGBoost."""

import os
import pickle
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from loguru import logger

if __package__:
    from .database import postgres_engine
    from .ranking import CatalogRanker
    from .schema import PostGet
else:
    from database import postgres_engine
    from ranking import CatalogRanker
    from schema import PostGet

from db_config import post_catalog_query


def load_model(model_path: str = "model.pkl"):
    if os.environ.get("IS_LMS", "0") == "1":
        model_path = os.environ["MODEL_PATH"]

    logger.info(f"Загрузка модели из файла {model_path}...")
    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Файл модели не найден: {model_path}")
    except Exception as e:
        raise RuntimeError(f"❌ Ошибка при загрузке модели: {e}") from e

    logger.success("Модель успешно загружена")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model(str(Path(__file__).with_name("model.pkl")))
    engine = postgres_engine()
    try:
        catalog_query = post_catalog_query(engine)
        with engine.connect() as conn:
            users = pd.read_sql(
                "SELECT * FROM public.andr_iv7_user_features", conn
            )
            posts = pd.read_sql(
                "SELECT * FROM public.andr_iv7_post_features", conn
            )
            texts = pd.read_sql(catalog_query, conn).set_index(
                "post_id", verify_integrity=True
            )
    finally:
        engine.dispose()

    missing = texts.index.difference(posts["post_id"])
    if len(missing):
        raise ValueError(
            f"У {len(missing)} постов из каталога нет признаков XGBoost."
        )
    app.state.ranker = CatalogRanker(
        model, users, posts[posts["post_id"].isin(texts.index)]
    )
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
