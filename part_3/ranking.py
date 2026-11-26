"""Общий контракт признаков CatBoost для обучения, оценки и сервиса."""

import pandas as pd

USER_COLUMNS = [
    "gender",
    "age",
    "country",
    "city",
    "exp_group",
    "os",
    "source",
]
DISTANCE_COLUMNS = [f"DistanceToCluster_{index}" for index in range(15)]
POST_COLUMNS = ["topic", "TextCluster", *DISTANCE_COLUMNS]
FEATURE_COLUMNS = ["hour", "month", *USER_COLUMNS, *POST_COLUMNS]
NUMERIC_CATEGORIES = ["hour", "month", "gender", "exp_group", "TextCluster"]
CATEGORY_COLUMNS = [
    *NUMERIC_CATEGORIES,
    "country",
    "city",
    "os",
    "source",
    "topic",
]


def encode_categories(frame, columns):
    for column in columns:
        values = frame[column].astype(str)
        if column in NUMERIC_CATEGORIES:
            values = values.str.replace(r"^(-?\d+)\.0$", r"\1", regex=True)
        frame[column] = values
    return frame


class CatalogRanker:
    def __init__(self, model, users, posts, popular_ids):
        self.model = model
        self.users = encode_categories(
            users.set_index("user_id", verify_integrity=True).loc[
                :, USER_COLUMNS
            ],
            [column for column in USER_COLUMNS if column in CATEGORY_COLUMNS],
        )
        self.posts = encode_categories(
            posts.set_index("post_id", verify_integrity=True)
            .sort_index()
            .loc[:, POST_COLUMNS],
            ["topic", "TextCluster"],
        ).astype(dict.fromkeys(DISTANCE_COLUMNS, "float32"), copy=False)
        self.popular_ids = [
            post_id for post_id in popular_ids if post_id in self.posts.index
        ]
        self.columns = list(model.feature_names_)
        if set(self.columns) != set(FEATURE_COLUMNS):
            raise ValueError(
                "Признаки модели CatBoost не совпадают с контрактом сервиса."
            )
        categories = {
            self.columns[index] for index in model.get_cat_feature_indices()
        }
        if categories != set(CATEGORY_COLUMNS):
            raise ValueError(
                "Категориальные признаки модели CatBoost "
                "не совпадают с контрактом."
            )

    def recommend(self, user_id, dt, limit, *, excluded_posts=()):
        if limit <= 0 or self.posts.empty:
            return []
        if user_id not in self.users.index:
            excluded = set(excluded_posts)
            return [
                post_id
                for post_id in self.popular_ids
                if post_id not in excluded
            ][:limit]
        user = self.users.loc[user_id].to_dict()
        posts = (
            self.posts[~self.posts.index.isin(excluded_posts)]
            if len(excluded_posts)
            else self.posts
        )
        if posts.empty:
            return []
        features = posts.assign(
            **user, hour=str(dt.hour), month=str(dt.month)
        ).loc[:, self.columns]
        scores = self.model.predict_proba(features, thread_count=1)[:, 1]
        return (
            pd.Series(scores, index=features.index)
            .nlargest(limit)
            .index.tolist()
        )
