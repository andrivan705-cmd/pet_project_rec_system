"""Один запрос на пользователя в начале его наблюдений в тестовом окне."""


def full_catalog_hitrate(events, recommend, k=5):
    hits = 0
    users = 0
    for user_id, history in events.groupby("user_id", sort=False):
        users += 1
        liked_posts = set(history.loc[history["target"].eq(1), "post_id"])
        if liked_posts:
            request_time = history["timestamp"].min()
            top_posts = recommend(user_id, request_time, k)
            hits += bool(liked_posts.intersection(top_posts))
    if not users:
        raise ValueError("В тестовом окне нет пользователей с просмотрами.")
    return hits / users, users
