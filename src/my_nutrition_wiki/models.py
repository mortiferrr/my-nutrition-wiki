from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

type Kind = Literal["profile", "plan", "event", "note", "summary"]
type Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\r\n]+$")
]
type Clock = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Slot(Model):
    name: Name
    time: Clock


class Item(Model):
    name: Name
    quantity: Name | None = None
    calories: float | None = Field(default=None, ge=0)
    protein_g: float | None = Field(default=None, ge=0)
    fat_g: float | None = Field(default=None, ge=0)
    carbs_g: float | None = Field(default=None, ge=0)

    def nutrition_labels(self) -> list[str]:
        nutrients = [
            f"{label} {value:g} г"
            for label, value in (
                ("белки", self.protein_g),
                ("жиры", self.fat_g),
                ("углеводы", self.carbs_g),
            )
            if value is not None
        ]
        if self.calories is not None:
            nutrients.insert(0, f"{self.calories:g} ккал")
        return nutrients


class Meal(Model):
    profile: str | None = None
    day: str | None = None
    time: Clock | None = None
    meal_type: Name | None = None
    items: list[Item] | None = None


class Intent(Model):
    """Данные, предложенные моделью до проверки прав и связей."""

    action: Literal["create", "edit", "delete", "read", "welcome", "help", "clarify"]
    kind: Kind | None = None
    target: str | None = None
    profile: str | None = None
    title: Name | None = None
    text: str | None = None
    timezone: str | None = None
    goal: str | None = None
    schedule: list[Slot] | None = None
    meals: list[Meal] = Field(default_factory=list[Meal])
    day: str | None = None
    links: list[str] | None = None
    selected: list[str] | None = None
    draft: bool = False
    question: str | None = None
    clear: list[str] = Field(default_factory=list[str])

    @property
    def is_general_clarification(self) -> bool:
        return self.action == "clarify" and self.kind is None


class Record(Model):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    kind: Kind
    user_id: int
    title: Name
    author: str
    created_at: date
    updated_at: date
    text: str = ""
    timezone: str = "Europe/Moscow"
    plan: str | None = None
    profile: str | None = None
    origin: str | None = None
    origin_title: str | None = None
    goal: str = ""
    schedule: list[Slot] = Field(default_factory=list[Slot])
    day: date | None = None
    time: Clock | None = None
    meal_type: Name | None = None
    items: list[Item] = Field(default_factory=list[Item])
    recorded_at: datetime | None = None
    links: list[str] = Field(default_factory=list[str])
    sources: list[str] = Field(default_factory=list[str])
    tags: list[str] = Field(default_factory=list[str])
