import pandas as pd

from part_4.analyze_ab import match_likes
from part_4.app import get_exp_group


def test_experiment_assignment_is_stable():
    expected = ["control", "control", "control", "test", "test"]
    users = [1, 2, 3, 4, 5]

    assert [get_exp_group(user) for user in users] == expected
    assert [get_exp_group(user) for user in reversed(users)] == expected[::-1]


def test_match_likes_checks_user_post_and_attribution_window():
    views = pd.DataFrame(
        {
            "view_id": [1, 2, 3],
            "user_id": [7, 7, 8],
            "exp_group": ["test", "test", "control"],
            "timestamp": [100, 101, 100],
            "recommendations": ["[10, 10, 20]", "[10]", "[]"],
        }
    )
    likes = pd.DataFrame(
        {
            "user_id": [7, 7, 7, 8],
            "post_id": [10, 10, 20, 10],
            "timestamp": [100, 100, 3700, 101],
        }
    )

    result = match_likes(views, likes)

    assert result["likes_per_view"].tolist() == [2, 0, 0]
    assert result["has_hit"].tolist() == [True, False, False]
