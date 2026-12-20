# FatSecret live integration verification

This is an opt-in smoke test for the real FatSecret Platform API through
ActualPlate's existing `POST /upload-image` backend route. It is deliberately
separate from the deterministic unit suite and never makes provider requests
during normal CI.

## What it verifies

- A real OAuth client-credentials request succeeds.
- Repeated token access reuses the in-process cached token.
- The backend's real upload route and nutrition-enrichment service complete
  a real FatSecret food search and food-details lookup.
- The provider response is normalized and returned with a valid food ID,
  a 100 g test mass, and finite, non-negative nutrient values.

The food-recognition and vision-service boundaries are stubbed with deterministic
test data. This keeps the check focused on FatSecret and avoids GPU inference,
model credentials, and external vision-service availability. The route, upload
validation, backend service flow, FatSecret client, OAuth, and provider API calls
remain real.

## Configure credentials safely

Use local environment variables, a local `.env` file (which must remain
untracked), or a secret manager. Never paste credentials into source code,
tests, pull-request descriptions, logs, or chat.

Required settings:

- `FATSECRET_CLIENT_ID`
- `FATSECRET_CLIENT_SECRET`
- `FATSECRET_LIVE_TESTS=1` to opt in
- `FATSECRET_LIVE_QUERY=banana` (optional; defaults to `banana`)

The backend's vision client and OpenRouter recognition client are constructed
during app import. If either key is absent, the test supplies a non-secret
placeholder for `VISION_API_TOKEN` and `OPENROUTER_API_KEY`. Both provider
boundaries are stubbed, so no vision or recognition request is made.

## Run manually

From the repository root, in a fresh Python process:

```powershell
$env:FATSECRET_CLIENT_ID = "<your-client-id>"
$env:FATSECRET_CLIENT_SECRET = "<your-client-secret>"
$env:FATSECRET_LIVE_TESTS = "1"
$env:FATSECRET_LIVE_QUERY = "banana"

python -m pytest integration_tests/test_fatsecret_live.py -m integration -v
```

Credentials can instead be placed in the local `.env` file. The test loads it
before importing the provider module. Do not commit that file.

The integration suite lives outside the configured default `tests/` path.
The CI workflow runs the normal mocked test suite and separately invokes this
live test with `FATSECRET_LIVE_TESTS=0`, verifying that it skips without
contacting FatSecret. No provider credentials or secrets are required by CI.

## Scope and limitations

This smoke test exercises the successful live authentication and food lookup
path. It does not intentionally submit invalid production credentials or
generate rate-limit traffic. Authentication rejection, retry limits, rate-limit
mapping, malformed payloads, and other failure paths remain covered by the
existing mocked unit tests.

A passing run verifies the configured FatSecret account and current provider
availability at the time of the test. It does not prove production deployment
configuration, multi-process token sharing, or long-term provider availability.
