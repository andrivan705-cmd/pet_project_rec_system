from typing import Literal

from pydantic import BaseModel


class PostGet(BaseModel):
    id: int
    text: str
    topic: str


class Response(BaseModel):
    exp_group: Literal["control", "test"]
    recommendations: list[PostGet]
