"""Параметры PostgreSQL для всех этапов проекта."""

import os
from pathlib import Path

from dotenv import dotenv_values


def database_settings():
    env_path = Path(__file__).resolve().with_name(".env")
    env_values = dotenv_values(
        env_path, encoding="utf-8-sig", interpolate=False
    )
    variables = {
        "host": "DB_HOST",
        "port": "DB_PORT",
        "dbname": "DB_NAME",
        "user": "DB_USER",
        "password": "DB_PASSWORD",
    }
    missing = [name for name in variables.values() if not env_values.get(name)]
    if missing:
        raise RuntimeError(
            f"Задайте параметры PostgreSQL в .env: {', '.join(missing)}"
        )
    os.environ.update({name: env_values[name] for name in variables.values()})
    settings = {key: os.environ[name] for key, name in variables.items()}
    settings["port"] = int(settings["port"])
    return settings


def postgres_connection():
    import psycopg2

    conn = psycopg2.connect(**database_settings())
    conn.autocommit = True
    return conn


def postgres_engine():
    from sqlalchemy import URL, create_engine

    settings = database_settings()
    return create_engine(
        URL.create(
            "postgresql+psycopg2",
            username=settings["user"],
            password=settings["password"],
            host=settings["host"],
            port=settings["port"],
            database=settings["dbname"],
        )
    )


def post_catalog_query(engine):
    """Поддерживает имя id из задания и post_id из существующей БД."""
    from sqlalchemy import inspect

    columns = inspect(engine).get_columns("post_text_df", schema="public")
    names = {column["name"] for column in columns}
    id_column = "post_id" if "post_id" in names else "id"
    return (
        f"SELECT {id_column} AS post_id, text, topic FROM public.post_text_df"
    )
