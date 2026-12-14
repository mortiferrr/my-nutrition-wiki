import pytest
from my_nutrition_wiki.models import Slot, Item


def test_invalid_meal_fields():
    with pytest.raises(ValueError):
        Slot(name="Обед", time="24:00")
    with pytest.raises(ValueError):
        Item(name=" ", calories=-1)
