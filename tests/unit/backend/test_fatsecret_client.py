import math
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
import requests

from backend.app.modules.nutrition.providers import fatsecret_client as client


@pytest.fixture(autouse=True)
def reset_token_cache():
    client._access_token = None
    client._token_expiry = 0.0
    yield
    client._access_token = None
    client._token_expiry = 0.0


def make_response(status=200, payload=None, text="private provider response body"):
    response = MagicMock()
    response.status_code = status
    response.text = text
    response.json.return_value = payload
    return response


def make_serving(
    unit="g",
    amount="100",
    *,
    description="100 g",
    calories="200",
    protein="4",
    fat="1",
    carbohydrate="45",
    fiber="2",
    sugar="1",
    sodium="3",
):
    serving = {
        "serving_description": description,
        "metric_serving_amount": amount,
        "metric_serving_unit": unit,
        "calories": calories,
        "protein": protein,
        "fat": fat,
        "carbohydrate": carbohydrate,
        "fiber": fiber,
        "sugar": sugar,
        "sodium": sodium,
    }
    return serving


def make_food_response(servings=None):
    return {
        "food": {
            "food_name": "White Rice",
            "food_id": "123",
            "food_type": "Generic",
            "food_url": "https://example.test/food/123",
            "servings": {
                "serving": servings if servings is not None else [make_serving()]
            },
        }
    }


def test_access_token_is_cached_until_expiry():
    response = make_response(
        payload={"access_token": "cached-token", "expires_in": 3600}
    )
    with patch.object(client.requests, "post", return_value=response) as mock_post:
        first = client.get_access_token()
        second = client.get_access_token()

    assert first == second == "cached-token"
    mock_post.assert_called_once()


def test_access_token_response_is_validated():
    response = make_response(payload={"access_token": "", "expires_in": 3600})
    with patch.object(client.requests, "post", return_value=response):
        with pytest.raises(client.FatSecretError) as error:
            client.get_access_token()

    assert error.value.code == "INVALID_RESPONSE"


def test_access_token_rejects_non_finite_lifetime():
    response = make_response(
        payload={"access_token": "token", "expires_in": "inf"}
    )
    with patch.object(client.requests, "post", return_value=response):
        with pytest.raises(client.FatSecretError) as error:
            client.get_access_token()

    assert error.value.code == "INVALID_RESPONSE"


def test_token_endpoint_authentication_failure_is_not_retried():
    response = make_response(status=401)
    with patch.object(client.requests, "post", return_value=response) as mock_post:
        with pytest.raises(client.FatSecretAuthenticationError):
            client.get_access_token()

    mock_post.assert_called_once()


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (400, "HTTP_ERROR"),
        (403, "ACCESS_DENIED"),
        (404, "ENDPOINT_NOT_FOUND"),
        (429, "RATE_LIMITED"),
        (500, "PROVIDER_UNAVAILABLE"),
    ],
)
def test_api_http_errors_are_consistent_and_do_not_expose_response_body(
    status, expected_code
):
    response = make_response(status=status)
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response) as mock_get,
    ):
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("rice")

    assert error.value.code == expected_code
    assert "private provider response body" not in str(error.value)
    assert "private provider response body" not in str(error.value.to_response())
    assert error.value.to_response()["provider_http_status"] == status
    if status == 429:
        assert error.value.retryable is True
    mock_get.assert_called_once()


def test_api_retries_once_after_http_401_with_a_new_token():
    search_response = make_response(payload={"foods": {"food": [{"food_id": "123"}]}})
    details_response = make_response(payload=make_food_response())
    unauthorized = make_response(status=401)
    with (
        patch.object(
            client,
            "get_access_token",
            side_effect=["rejected-token", "refreshed-token", "refreshed-token"],
        ) as mock_token,
        patch.object(
            client.requests,
            "get",
            side_effect=[unauthorized, search_response, details_response],
        ) as mock_get,
    ):
        result = client.search_food("rice")

    assert result["food_name"] == "White Rice"
    assert mock_get.call_count == 3
    assert mock_token.call_count == 3
    assert mock_get.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer rejected-token"
    assert mock_get.call_args_list[1].kwargs["headers"]["Authorization"] == "Bearer refreshed-token"
    assert mock_get.call_args_list[2].kwargs["headers"]["Authorization"] == "Bearer refreshed-token"


def test_repeated_401_fails_after_exactly_one_retry():
    unauthorized = make_response(status=401)
    with (
        patch.object(client, "get_access_token", side_effect=["old-token", "new-token"]),
        patch.object(client.requests, "get", return_value=unauthorized) as mock_get,
    ):
        with pytest.raises(client.FatSecretAuthenticationError) as error:
            client.search_food("rice")

    assert error.value.code == "AUTHENTICATION_FAILED"
    assert mock_get.call_count == 2


def test_provider_oauth_error_code_13_also_refreshes_once():
    invalid_token_payload = make_response(payload={"error": {"code": "13", "message": "secret"}})
    search_response = make_response(payload={"foods": {"food": [{"food_id": "123"}]}})
    details_response = make_response(payload=make_food_response())
    with (
        patch.object(
            client,
            "get_access_token",
            side_effect=["old-token", "new-token", "new-token"],
        ),
        patch.object(
            client.requests,
            "get",
            side_effect=[invalid_token_payload, search_response, details_response],
        ) as mock_get,
    ):
        result = client.search_food("rice")

    assert result["food_id"] == "123"
    assert mock_get.call_count == 3


def test_provider_rate_limit_error_code_is_preserved_without_raw_message():
    response = make_response(
        payload={"error": {"code": "11", "message": "sensitive provider details"}}
    )
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response) as mock_get,
    ):
        with pytest.raises(client.FatSecretRateLimitError) as error:
            client.search_food("rice")

    assert error.value.code == "RATE_LIMITED"
    assert error.value.provider_code == "11"
    assert "sensitive provider details" not in str(error.value)
    assert "sensitive provider details" not in str(error.value.to_response())
    mock_get.assert_called_once()


def test_network_timeout_becomes_typed_provider_error():
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(
            client.requests,
            "get",
            side_effect=requests.Timeout("request timed out"),
        ),
    ):
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("rice")

    assert error.value.code == "TIMEOUT"
    assert error.value.retryable is True


def test_search_returns_food_not_found_for_empty_results():
    response = make_response(payload={"foods": {"food": []}})
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response),
    ):
        with pytest.raises(client.FatSecretNotFoundError) as error:
            client.search_food("unknown food")

    assert error.value.code == "FOOD_NOT_FOUND"


def test_search_rejects_malformed_food_search_payload():
    response = make_response(payload={"foods": {"food": "not-a-food-record"}})
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response),
    ):
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("rice")

    assert error.value.code == "INVALID_RESPONSE"


def test_normalization_prefers_100_gram_serving_over_millilitres():
    response = make_food_response(
        [
            make_serving("ml", "100", description="100 ml", calories="80"),
            make_serving("g", "50", description="50 g", calories="90"),
            make_serving("g", "100", description="100 g", calories="200"),
        ]
    )

    result = client.normalize_food_response(response)

    assert result["reference_serving"]["grams"] == 100.0
    assert result["reference_serving"]["unit"] == "g"
    assert result["reference_serving"]["calories"] == 200.0
    assert len(result["servings"]) == 3


def test_ounce_serving_is_converted_to_grams():
    response = make_food_response(
        [make_serving("oz", "2", description="2 oz")]
    )

    result = client.normalize_food_response(response)

    assert math.isclose(
        result["reference_serving"]["grams"],
        2 * client.OUNCES_TO_GRAMS,
    )
    assert result["reference_serving"]["unit"] == "g"


def test_millilitre_only_serving_is_not_treated_as_grams():
    response = make_food_response(
        [make_serving("ml", "100", description="100 ml")]
    )

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "SERVING_WEIGHT_UNAVAILABLE"


@pytest.mark.parametrize("bad_value", ["NaN", "inf", "-inf", "-1", "not-a-number"])
def test_invalid_nutrient_values_are_rejected(bad_value):
    response = make_food_response(
        [make_serving(calories=bad_value)]
    )

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


@pytest.mark.parametrize("bad_value", ["NaN", "inf", "0", "-1", None])
def test_invalid_metric_serving_amount_is_rejected(bad_value):
    response = make_food_response(
        [make_serving("g", bad_value)]
    )

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


def test_missing_required_food_fields_are_rejected():
    response = make_food_response()
    del response["food"]["food_name"]

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


@pytest.mark.parametrize(
    "nutrient",
    ["calories", "protein", "fat", "carbohydrate", "fiber", "sugar", "sodium"],
)
def test_missing_required_nutrients_are_rejected(nutrient):
    serving = make_serving()
    del serving[nutrient]
    response = make_food_response([serving])

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


def test_invalid_json_response_is_typed_without_leaking_body():
    response = make_response(text="secret provider body")
    response.json.side_effect = ValueError("could not parse secret provider body")
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response),
    ):
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("rice")

    assert error.value.code == "INVALID_RESPONSE"
    assert "secret provider body" not in str(error.value)



def test_access_token_refreshes_before_expiry():
    responses = [
        make_response(payload={"access_token": "short-lived", "expires_in": 61}),
        make_response(payload={"access_token": "refreshed", "expires_in": 3600}),
    ]
    with (
        patch.object(client.time, "monotonic", side_effect=[100, 102, 102, 102]),
        patch.object(client.requests, "post", side_effect=responses) as mock_post,
    ):
        assert client.get_access_token() == "short-lived"
        assert client.get_access_token() == "refreshed"

    assert mock_post.call_count == 2


def test_concurrent_token_requests_share_one_refresh():
    response = make_response(
        payload={"access_token": "shared-token", "expires_in": 3600}
    )

    def slow_token_request(*args, **kwargs):
        time.sleep(0.02)
        return response

    with (
        patch.object(client.requests, "post", side_effect=slow_token_request) as mock_post,
        ThreadPoolExecutor(max_workers=6) as executor,
    ):
        tokens = list(executor.map(lambda _: client.get_access_token(), range(6)))

    assert tokens == ["shared-token"] * 6
    mock_post.assert_called_once()


@pytest.mark.parametrize("food_id", ["0", "-1", "1.5", "9" * 20, True, None])
def test_invalid_food_ids_are_rejected(food_id):
    with pytest.raises(client.FatSecretError) as error:
        client._normalize_food_id(food_id)

    assert error.value.code == "INVALID_RESPONSE"


def test_food_type_must_match_supported_provider_values():
    response = make_food_response()
    response["food"]["food_type"] = "Unknown"

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


def test_invalid_food_url_is_rejected():
    response = make_food_response()
    response["food"]["food_url"] = "javascript:alert(1)"

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"


def test_http_rate_limit_preserves_provider_code_without_exposing_body():
    response = make_response(
        status=429,
        payload={
            "error": {
                "code": "11",
                "message": "private provider diagnostic",
            }
        },
        text="private raw response body",
    )
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(client.requests, "get", return_value=response),
    ):
        with pytest.raises(client.FatSecretRateLimitError) as error:
            client.search_food("rice")

    result = error.value.to_response()
    assert result["provider_code"] == "11"
    assert result["provider_http_status"] == 429
    assert "private provider diagnostic" not in str(result)
    assert "private raw response body" not in str(result)


def test_token_endpoint_parses_provider_error_code_safely():
    response = make_response(
        payload={"error": {"code": "13", "message": "private token diagnostic"}}
    )
    with patch.object(client.requests, "post", return_value=response):
        with pytest.raises(client.FatSecretAuthenticationError) as error:
            client.get_access_token()

    assert error.value.provider_code == "13"
    assert "private token diagnostic" not in str(error.value.to_response())




def test_blank_food_query_is_rejected_before_network_request():
    with patch.object(client.requests, "get") as mock_get:
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("   ")

    assert error.value.code == "INVALID_REQUEST"
    mock_get.assert_not_called()


def test_food_details_must_match_the_searched_food_identifier():
    search_response = make_response(payload={"foods": {"food": [{"food_id": "123"}]}})
    details_response = make_response(
        payload=make_food_response()
        | {"food": make_food_response()["food"] | {"food_id": "456"}}
    )
    with (
        patch.object(client, "get_access_token", return_value="token"),
        patch.object(
            client.requests,
            "get",
            side_effect=[search_response, details_response],
        ),
    ):
        with pytest.raises(client.FatSecretError) as error:
            client.search_food("rice")

    assert error.value.code == "INVALID_RESPONSE"



def test_malformed_food_url_is_rejected_as_typed_provider_error():
    response = make_food_response()
    response["food"]["food_url"] = "https://["

    with pytest.raises(client.FatSecretError) as error:
        client.normalize_food_response(response)

    assert error.value.code == "INVALID_RESPONSE"
