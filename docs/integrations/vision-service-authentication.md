# Backend-to-Vision-Service authentication

The Backend and Vision Service require the same non-empty `VISION_API_TOKEN`.
Authentication is mandatory; there is no unauthenticated inference mode.

## Configuration

Configure `VISION_API_TOKEN` as a secret in both runtime environments:

- Backend: the client reads it when `VisionServiceClient` is constructed.
- Vision Service: application configuration validates it during import/startup.

A missing or blank value prevents the corresponding application from starting
with a configuration error. Do not use a committed value, a default token, or
an empty value in production.

Generate a strong token locally:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Copy the generated value into both secret stores without adding it to source
code, container image layers, pull-request descriptions, logs, or chat. Rotate
both configured values together so that the Backend and Vision Service remain
synchronized.

## HTTP contract

The Backend sends the token on `POST /detect` using the `x-api-token` header.
The Vision Service compares the supplied value with the configured secret using
`secrets.compare_digest()`.

- Missing header: HTTP 401 with a controlled `Missing API token.` response.
- Incorrect header: HTTP 401 with a controlled `Invalid API token.` response.
- Correct header: the request continues to image validation and food analysis.

Authentication is checked before the food-analysis use case is invoked. An
unauthenticated request therefore cannot trigger model initialization or
inference. Authentication does not depend on model readiness.

The service does not include supplied or configured token values in response
details or application authentication logs.
