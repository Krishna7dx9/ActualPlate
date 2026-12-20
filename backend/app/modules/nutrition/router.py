from fastapi import APIRouter, HTTPException, Query

from backend.app.modules.nutrition.service import (
    InvalidFoodNameError,
    MAX_FOOD_NAME_LENGTH,
    get_food_nutrition,
)


router = APIRouter()

_PROVIDER_ERROR_STATUS = {
    "FOOD_NOT_FOUND": 404,
    "RATE_LIMITED": 503,
    "PROVIDER_UNAVAILABLE": 503,
    "NETWORK_ERROR": 503,
    "TIMEOUT": 504,
    "AUTHENTICATION_FAILED": 502,
    "ACCESS_DENIED": 502,
    "ENDPOINT_NOT_FOUND": 502,
    "HTTP_ERROR": 502,
    "PROVIDER_ERROR": 502,
    "INVALID_RESPONSE": 502,
    "INVALID_PROVIDER_RESPONSE": 502,
    "INVALID_NUTRITION_DATA": 502,
}


@router.get("/nutrition/search", name="nutrition_search")
def nutrition_search(
    food: str = Query(
        ...,
        min_length=1,
        max_length=MAX_FOOD_NAME_LENGTH,
        description="Food name to search",
    ),
):
    try:
        result = get_food_nutrition(food)
    except InvalidFoodNameError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if "error" in result:
        status_code = _PROVIDER_ERROR_STATUS.get(result.get("code"), 502)
        raise HTTPException(status_code=status_code, detail=result)

    return result
