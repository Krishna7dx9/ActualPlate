from fastapi import APIRouter, Query

from backend.app.modules.nutrition.service import get_food_nutrition


router = APIRouter()


@router.get("/nutrition")
def nutrition(
    food: str = Query(..., description="Food name to search"),
):
    return get_food_nutrition(food)
