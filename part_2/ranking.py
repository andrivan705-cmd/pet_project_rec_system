"""Временные признаки и ранжирование XGBoost для сервиса и ноутбука."""

import numpy as np
import pandas as pd


def time_features(dt):
    hour = dt.hour
    weekday = dt.weekday()
    return {
        "hour": hour,
        "day_of_week": weekday,
        "month": dt.month,
        "day_of_month": dt.day,
        "is_weekend": int(weekday >= 5),
        "time_of_day": np.searchsorted([4, 11, 17], hour),
        "sin_hour": np.sin(2 * np.pi * hour / 24),
        "cos_hour": np.cos(2 * np.pi * hour / 24),
        "sin_dow": np.sin(2 * np.pi * weekday / 7),
        "cos_dow": np.cos(2 * np.pi * weekday / 7),
    }


class CatalogRanker:
    def __init__(self, model, users, posts):
        self.model = model
        self.users = users.set_index("user_id", verify_integrity=True)
        self.default_user = self.users.mean().to_dict()
        self.posts = posts.set_index(
            "post_id", verify_integrity=True
        ).sort_index()
        self.columns = list(model.feature_names_in_)
        available = (
            set(self.users.columns)
            | set(self.posts.columns)
            | set(time_features(pd.Timestamp(0)))
        )
        missing = sorted(set(self.columns) - available)
        if missing:
            raise ValueError(f"Отсутствуют признаки XGBoost: {missing}")

    def recommend(self, user_id, dt, limit, *, excluded_posts=()):
        if limit <= 0 or self.posts.empty:
            return []
        user = (
            self.users.loc[user_id].to_dict()
            if user_id in self.users.index
            else self.default_user
        )
        posts = (
            self.posts[~self.posts.index.isin(excluded_posts)]
            if len(excluded_posts)
            else self.posts
        )
        if posts.empty:
            return []
        features = posts.assign(**user, **time_features(dt)).loc[
            :, self.columns
        ]
        scores = self.model.predict_proba(features)[:, 1]
        return (
            pd.Series(scores, index=features.index)
            .nlargest(limit)
            .index.tolist()
        )
