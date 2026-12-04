"""Entities and their canonical IDs (`type:slug`)."""

import re
from typing import Any

from pydantic import BaseModel, Field, computed_field

from ontology.ontology.types import EntityType

_SLUG_DISALLOWED = re.compile(r"[^a-z0-9]+")
SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]*$"


def slugify(value: str) -> str:
    """Lowercase, hyphen-separated slug; a pure function, stable across runs."""
    return _SLUG_DISALLOWED.sub("-", value.lower()).strip("-")


class Entity(BaseModel):
    """A node in the graph. `slug` defaults to slugify(name); `id` is always
    `type:slug`, so the same input produces the same canonical ID everywhere."""

    type: EntityType
    name: str = Field(min_length=1)
    slug: str | None = Field(default=None, pattern=SLUG_PATTERN)

    def model_post_init(self, __context: Any, /) -> None:
        if self.slug is None:
            self.slug = slugify(self.name)

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.type}:{self.slug}"
