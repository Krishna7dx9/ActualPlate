from unittest.mock import MagicMock, patch

from backend.app.modules.food_analysis.providers.food_recognition import detect_food


def test_detect_food_uses_verified_media_type_in_data_uri():
    response = MagicMock()
    response.choices[0].message.content = "[]"

    with patch(
        "backend.app.modules.food_analysis.providers.food_recognition.client.chat.completions.create",
        return_value=response,
    ) as mock_create:
        result = detect_food(b"original-png-content", media_type="image/png")

    assert result == []
    message_content = mock_create.call_args.kwargs["messages"][0]["content"]
    image_url = message_content[1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
