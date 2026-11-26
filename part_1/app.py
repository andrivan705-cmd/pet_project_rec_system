from typing import List

from database import postgres_connection
from fastapi import Depends, FastAPI, HTTPException
from helpers import get_feed, get_post, get_recommended_feed, get_user
from schema import FeedGet, PostGet, UserGet

app = FastAPI()


def get_conn():
    """
    Создаёт и возвращает подключение к PostgreSQL через psycopg2.
    """
    conn = postgres_connection()
    try:
        yield conn
    finally:
        conn.close()


@app.get("/user/{id}", response_model=UserGet)
def handle_get_user(id: int, conn=Depends(get_conn)) -> UserGet:
    """
    Получить информацию о пользователе по ID.
    """
    # 1. Запрашиваем пользователя из БД через функцию слоя DAL
    user = get_user(conn, id)

    # 2. Если функция вернула None, генерируем стандартную HTTP-ошибку 404
    if user is None:
        raise HTTPException(status_code=404, detail="user not found")

    # 3. FastAPI автоматически преобразует результат в схему UserGet.
    return user


@app.get("/post/{id}", response_model=PostGet)
def handle_get_post(id: int, conn=Depends(get_conn)) -> PostGet:
    """
    Получить информацию о посте по его ID.
    """
    # 1. Запрашиваем пост из базы данных
    post = get_post(conn, id)

    # 2. Проверяем на существование
    if post is None:
        raise HTTPException(status_code=404, detail="post not found")

    # 3. Возвращаем найденный пост
    return post


@app.get("/user/{id}/feed", response_model=List[FeedGet])
def handle_get_user_feed(
    id: int, limit: int = 10, conn=Depends(get_conn)
) -> List[FeedGet]:
    """
    Получить список действий пользователя (лайки, просмотры) по его ID.
    """
    # Вызываем get_feed, передавая id как user_id. Возвращает List[Feed]
    feed = get_feed(conn, user_id=id, limit=limit)
    return feed


@app.get("/post/{id}/feed", response_model=List[FeedGet])
def handle_get_post_feed(
    id: int, limit: int = 10, conn=Depends(get_conn)
) -> List[FeedGet]:
    """
    Получить список действий пользователей с заданным постом.
    """
    # Вызываем get_feed, передавая id как post_id. Возвращает List[Feed]
    feed = get_feed(conn, post_id=id, limit=limit)
    return feed


@app.get("/post/recommendations/", response_model=List[PostGet])
def recommended_posts(
    id: int, limit: int = 10, conn=Depends(get_conn)
) -> List[PostGet]:
    """
    Получить рекомендованные посты (baseline-версия).
    """
    # Запрашиваем топ-N самых залайканных постов. Возвращает List[Post]
    recommendations = get_recommended_feed(conn, id, limit)
    return recommendations
