"""Reliable FatSecret OAuth and food-data integration.

Provider-specific HTTP, authentication, and payload validation live here.
Callers receive normalized food records or a typed FatSecretError; raw
provider response bodies are never included in errors or application output.
"""

import math
import os
import re
import threading
import time
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv


load_dotenv()

CLIENT_ID = os.getenv("FATSECRET_CLIENT_ID") or ""
CLIENT_SECRET = os.getenv("FATSECRET_CLIENT_SECRET") or ""

if not CLIENT_ID or not CLIENT_SECRET:
    raise RuntimeError(
        "FATSECRET_CLIENT_ID and FATSECRET_CLIENT_SECRET must be set."
    )

TOKEN_URL = "https://oauth.fatsecret.com/connect/token"
API_URL = "https://platform.fatsecret.com/rest/server.api"
REQUEST_TIMEOUT_SECONDS = 10
TOKEN_REFRESH_SKEW_SECONDS = 60
OUNCES_TO_GRAMS = 28.349523125


class FatSecretError(RuntimeError):
    """Safe, structured failure from the FatSecret provider boundary."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int | None = None,
        provider_code: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.provider_code = provider_code
        self.retryable = retryable

    def to_response(self) -> dict:
        """Return only safe, structured details suitable for an API response."""
        result = {"error": self.message, "code": self.code}
        if self.http_status is not None:
            result["provider_http_status"] = self.http_status
        if self.provider_code is not None:
            result["provider_code"] = self.provider_code
        if self.retryable:
            result["retryable"] = True
        return result


class FatSecretAuthenticationError(FatSecretError):
    """The access token or provider credentials were rejected."""


class FatSecretRateLimitError(FatSecretError):
    """FatSecret rejected the request because a rate limit was reached."""


class FatSecretNotFoundError(FatSecretError):
    """The requested food does not exist in the provider catalogue."""


_access_token: str | None = None
_token_expiry = 0.0
_token_lock = threading.Lock()


def _safe_provider_code(value) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    candidate = str(value).strip()
    return candidate if re.fullmatch(r"[0-9]{1,5}", candidate) else None


def _read_json(response, *, operation: str) -> dict:
    try:
        payload = response.json()
    except (TypeError, ValueError) as exc:
        raise FatSecretError(
            "INVALID_RESPONSE",
            f"FatSecret returned an invalid JSON response during {operation}.",
            http_status=getattr(response, "status_code", None),
        ) from exc

    if not isinstance(payload, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            f"FatSecret returned an invalid response during {operation}.",
            http_status=getattr(response, "status_code", None),
        )
    return payload


def _provider_code_from_response(response) -> str | None:
    """Read only a bounded provider error code; never retain its raw message."""
    try:
        payload = response.json()
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("error"), dict):
        return None
    return _safe_provider_code(payload["error"].get("code"))


def _raise_for_http_status(response, *, operation: str) -> None:
    status = response.status_code
    if status < 400:
        return
    provider_code = _provider_code_from_response(response)

    if status == 401:
        raise FatSecretAuthenticationError(
            "AUTHENTICATION_FAILED",
            "FatSecret rejected the access token or client credentials.",
            http_status=status,
            provider_code=provider_code,
        )
    if status == 403:
        raise FatSecretError(
            "ACCESS_DENIED",
            "FatSecret denied access to this API operation.",
            http_status=status,
            provider_code=provider_code,
        )
    if status == 404:
        if provider_code == "211":
            raise FatSecretNotFoundError(
                "FOOD_NOT_FOUND",
                "The requested food was not found by FatSecret.",
                http_status=status,
                provider_code=provider_code,
            )
        raise FatSecretError(
            "ENDPOINT_NOT_FOUND",
            f"FatSecret endpoint was not found during {operation}.",
            http_status=status,
            provider_code=provider_code,
        )
    if status == 429:
        raise FatSecretRateLimitError(
            "RATE_LIMITED",
            "FatSecret rate limit reached. Try again later.",
            http_status=status,
            provider_code=provider_code,
            retryable=True,
        )
    if status == 408:
        raise FatSecretError(
            "TIMEOUT",
            "FatSecret did not respond before the request timed out.",
            http_status=status,
            provider_code=provider_code,
            retryable=True,
        )
    if status >= 500:
        raise FatSecretError(
            "PROVIDER_UNAVAILABLE",
            "FatSecret is temporarily unavailable.",
            http_status=status,
            provider_code=provider_code,
            retryable=True,
        )

    raise FatSecretError(
        "HTTP_ERROR",
        f"FatSecret rejected the request with HTTP status {status}.",
        http_status=status,
        provider_code=provider_code,
    )


def _raise_for_provider_error(payload: dict, *, operation: str) -> None:
    if "error" not in payload:
        return

    provider_error = payload["error"]
    details = provider_error if isinstance(provider_error, dict) else {}
    provider_code = _safe_provider_code(details.get("code"))

    if provider_code == "13":
        raise FatSecretAuthenticationError(
            "AUTHENTICATION_FAILED",
            "FatSecret rejected the access token.",
            provider_code=provider_code,
        )
    if provider_code in {"11", "12"}:
        raise FatSecretRateLimitError(
            "RATE_LIMITED",
            "FatSecret rate limit reached. Try again later.",
            provider_code=provider_code,
            retryable=True,
        )
    if provider_code == "20":
        raise FatSecretError(
            "PROVIDER_UNAVAILABLE",
            "FatSecret is temporarily unavailable.",
            provider_code=provider_code,
            retryable=True,
        )
    if provider_code == "24":
        raise FatSecretError(
            "TIMEOUT",
            "FatSecret reported a request timeout.",
            provider_code=provider_code,
            retryable=True,
        )
    if provider_code == "211":
        raise FatSecretNotFoundError(
            "FOOD_NOT_FOUND",
            "The requested food was not found by FatSecret.",
            provider_code=provider_code,
        )

    raise FatSecretError(
        "PROVIDER_ERROR",
        f"FatSecret reported an error during {operation}.",
        provider_code=provider_code,
    )


def _raise_transport_error(exc: requests.RequestException, *, operation: str):
    if isinstance(exc, requests.Timeout):
        raise FatSecretError(
            "TIMEOUT",
            f"FatSecret timed out during {operation}.",
            retryable=True,
        ) from exc
    raise FatSecretError(
        "NETWORK_ERROR",
        f"Could not communicate with FatSecret during {operation}.",
        retryable=True,
    ) from exc


def _invalidate_access_token(rejected_token: str) -> None:
    """Invalidate only the token rejected by the provider, not a newer token."""
    global _access_token, _token_expiry

    with _token_lock:
        if _access_token == rejected_token:
            _access_token = None
            _token_expiry = 0.0


def get_access_token() -> str:
    """Return a cached OAuth token, refreshing shortly before its expiry."""
    global _access_token, _token_expiry

    if _access_token and time.monotonic() < _token_expiry:
        return _access_token

    with _token_lock:
        # Recheck after taking the lock so concurrent callers share one refresh.
        if _access_token and time.monotonic() < _token_expiry:
            return _access_token

        try:
            response = requests.post(
                TOKEN_URL,
                data={"grant_type": "client_credentials", "scope": "basic"},
                auth=(CLIENT_ID, CLIENT_SECRET),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            _raise_transport_error(exc, operation="OAuth token retrieval")

        _raise_for_http_status(response, operation="OAuth token retrieval")
        data = _read_json(response, operation="OAuth token retrieval")
        _raise_for_provider_error(data, operation="OAuth token retrieval")

        token = data.get("access_token")
        expires_in = data.get("expires_in")
        if not isinstance(token, str) or not token.strip():
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret OAuth response did not contain a valid access token.",
            )
        if isinstance(expires_in, bool):
            valid_expiry = False
        else:
            try:
                expiry_seconds = float(expires_in)
                valid_expiry = math.isfinite(expiry_seconds) and expiry_seconds > 0
            except (TypeError, ValueError, OverflowError):
                valid_expiry = False
        if not valid_expiry:
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret OAuth response contained an invalid token lifetime.",
            )

        _access_token = token
        _token_expiry = time.monotonic() + max(
            expiry_seconds - TOKEN_REFRESH_SKEW_SECONDS,
            0.0,
        )
        return _access_token


def _request_api(params: dict, *, operation: str) -> dict:
    """Execute one API operation, retrying once only when authentication fails."""
    for attempt in range(2):
        token = get_access_token()
        try:
            response = requests.get(
                API_URL,
                headers={"Authorization": f"Bearer {token}"},
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            _raise_transport_error(exc, operation=operation)

        try:
            _raise_for_http_status(response, operation=operation)
            payload = _read_json(response, operation=operation)
            _raise_for_provider_error(payload, operation=operation)
            return payload
        except FatSecretAuthenticationError:
            # Never leave a token in the cache after the provider rejects it,
            # including when the one permitted retry has also failed.
            _invalidate_access_token(token)
            if attempt == 0:
                continue
            raise

    # The loop always returns or raises; this guard keeps the contract explicit.
    raise FatSecretAuthenticationError(
        "AUTHENTICATION_FAILED",
        "FatSecret rejected the refreshed access token.",
    )


def _positive_finite_number(value, *, field: str) -> float:
    if isinstance(value, bool):
        valid = False
    else:
        try:
            number = float(value)
            valid = math.isfinite(number) and number > 0
        except (TypeError, ValueError, OverflowError):
            valid = False

    if not valid:
        raise FatSecretError(
            "INVALID_RESPONSE",
            f"FatSecret returned an invalid {field} value.",
        )
    return number


def _non_negative_finite_number(
    serving: dict,
    *,
    field: str,
    required: bool,
) -> float:
    if field not in serving:
        if required:
            raise FatSecretError(
                "INVALID_RESPONSE",
                f"FatSecret serving is missing the {field} nutrient.",
            )
        return 0.0

    value = serving[field]
    if isinstance(value, bool):
        valid = False
    else:
        try:
            number = float(value)
            valid = math.isfinite(number) and number >= 0
        except (TypeError, ValueError, OverflowError):
            valid = False

    if not valid:
        raise FatSecretError(
            "INVALID_RESPONSE",
            f"FatSecret returned an invalid {field} nutrient value.",
        )
    return number


def _normalize_serving(serving: dict) -> dict:
    if not isinstance(serving, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid serving record.",
        )

    description = serving.get("serving_description")
    if not isinstance(description, str) or not description.strip():
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret serving is missing a valid description.",
        )

    amount_value = serving.get("metric_serving_amount")
    unit_value = serving.get("metric_serving_unit")
    if amount_value in (None, "") and unit_value in (None, ""):
        amount = None
        unit = None
    elif amount_value in (None, "") or unit_value in (None, ""):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned incomplete metric serving information.",
        )
    else:
        amount = _positive_finite_number(
            amount_value,
            field="metric serving amount",
        )
        if not isinstance(unit_value, str):
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret returned an invalid metric serving unit.",
            )
        unit = unit_value.strip().lower()
        if unit not in {"g", "gm", "ml", "oz"}:
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret returned an unsupported metric serving unit.",
            )

    nutrients = {
        "calories": _non_negative_finite_number(
            serving, field="calories", required=True
        ),
        "protein": _non_negative_finite_number(
            serving, field="protein", required=True
        ),
        "fat": _non_negative_finite_number(
            serving, field="fat", required=True
        ),
        "carbohydrate": _non_negative_finite_number(
            serving, field="carbohydrate", required=True
        ),
        "fiber": _non_negative_finite_number(
            serving, field="fiber", required=True
        ),
        "sugar": _non_negative_finite_number(
            serving, field="sugar", required=True
        ),
        "sodium": _non_negative_finite_number(
            serving, field="sodium", required=True
        ),
    }

    return {
        "serving_description": description.strip(),
        "metric_serving_amount": amount,
        "metric_serving_unit": unit,
        **nutrients,
    }


def _normalize_food_id(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid food identifier.",
        )
    food_id = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,19}", food_id):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid food identifier.",
        )
    try:
        numeric_id = int(food_id)
    except ValueError as exc:
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid food identifier.",
        ) from exc
    if numeric_id <= 0 or numeric_id > 2**63 - 1:
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid food identifier.",
        )
    return str(numeric_id)


def get_food_details(food_id: str) -> dict:
    """Fetch a food record after validating its provider identifier."""
    normalized_id = _normalize_food_id(food_id)
    return _request_api(
        {
            "method": "food.get",
            "food_id": normalized_id,
            "format": "json",
        },
        operation="food details lookup",
    )


def normalize_food_response(food_data: dict) -> dict:
    """Validate a FatSecret food record and normalize its reference serving to g."""
    if not isinstance(food_data, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret returned an invalid food details response.",
        )

    food = food_data.get("food")
    if not isinstance(food, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret response did not contain a valid food record.",
        )

    food_name = food.get("food_name")
    food_type = food.get("food_type")
    if not isinstance(food_name, str) or not food_name.strip():
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food record is missing a valid food name.",
        )
    if (
        not isinstance(food_type, str)
        or food_type.strip() not in {"Brand", "Generic"}
    ):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food record contains an unsupported food type.",
        )
    food_id = _normalize_food_id(food.get("food_id"))

    food_url = food.get("food_url")
    if food_url is not None:
        if not isinstance(food_url, str) or not food_url.strip():
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret food record contains an invalid food URL.",
            )
        try:
            parsed_url = urlsplit(food_url.strip())
        except ValueError as exc:
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret food record contains an invalid food URL.",
            ) from exc
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise FatSecretError(
                "INVALID_RESPONSE",
                "FatSecret food record contains an invalid food URL.",
            )
        food_url = food_url.strip()

    servings_container = food.get("servings")
    if not isinstance(servings_container, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food record did not contain serving information.",
        )
    raw_servings = servings_container.get("serving")
    if isinstance(raw_servings, dict):
        raw_servings = [raw_servings]
    if not isinstance(raw_servings, list) or not raw_servings:
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food record did not contain any servings.",
        )

    servings = [_normalize_serving(item) for item in raw_servings]
    mass_servings = []
    for serving in servings:
        unit = serving["metric_serving_unit"]
        amount = serving["metric_serving_amount"]
        if unit in {"g", "gm"} and amount is not None:
            mass_servings.append((serving, amount))
        elif unit == "oz" and amount is not None:
            grams = amount * OUNCES_TO_GRAMS
            if not math.isfinite(grams) or grams <= 0:
                raise FatSecretError(
                    "INVALID_RESPONSE",
                    "FatSecret serving weight could not be converted to grams.",
                )
            mass_servings.append((serving, grams))

    if not mass_servings:
        raise FatSecretError(
            "SERVING_WEIGHT_UNAVAILABLE",
            "FatSecret did not provide a serving weight in grams or ounces.",
        )

    reference = next(
        (
            item
            for item in mass_servings
            if item[0]["metric_serving_unit"] in {"g", "gm"}
            and math.isclose(item[1], 100.0, rel_tol=0.0, abs_tol=1e-6)
        ),
        None,
    )
    if reference is None:
        reference = next(
            (item for item in mass_servings if item[0]["metric_serving_unit"] in {"g", "gm"}),
            mass_servings[0],
        )

    reference_serving, reference_grams = reference
    return {
        "food_name": food_name.strip(),
        "food_id": food_id,
        "food_type": food_type.strip(),
        "food_url": food_url,
        "reference_serving": {
            "description": reference_serving["serving_description"],
            "grams": reference_grams,
            "unit": "g",
            "calories": reference_serving["calories"],
            "protein": reference_serving["protein"],
            "fat": reference_serving["fat"],
            "carbohydrate": reference_serving["carbohydrate"],
            "fiber": reference_serving["fiber"],
            "sugar": reference_serving["sugar"],
            "sodium": reference_serving["sodium"],
        },
        "servings": servings,
    }


def search_food(food_name: str) -> dict:
    """Find the best FatSecret match and return validated, normalized nutrition data."""
    if not isinstance(food_name, str) or not food_name.strip():
        raise FatSecretError(
            "INVALID_REQUEST",
            "Food name must be a non-empty string.",
        )

    data = _request_api(
        {
            "method": "foods.search",
            "search_expression": food_name.strip(),
            "format": "json",
            "max_results": 1,
        },
        operation="food search",
    )

    foods = data.get("foods")
    if not isinstance(foods, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food search returned an invalid response structure.",
        )
    search_results = foods.get("food")
    if search_results in (None, []):
        raise FatSecretNotFoundError(
            "FOOD_NOT_FOUND",
            "No matching food was found in FatSecret.",
        )
    if isinstance(search_results, dict):
        search_results = [search_results]
    if not isinstance(search_results, list) or not search_results:
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food search returned invalid food results.",
        )
    first_food = search_results[0]
    if not isinstance(first_food, dict):
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food search returned an invalid food record.",
        )

    food_id = _normalize_food_id(first_food.get("food_id"))
    normalized_food = normalize_food_response(get_food_details(food_id))
    if normalized_food["food_id"] != food_id:
        raise FatSecretError(
            "INVALID_RESPONSE",
            "FatSecret food details did not match the requested food identifier.",
        )
    return normalized_food
