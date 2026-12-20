# System Overview

ActualPlate is a containerized AI pipeline that estimates food volume, weight, and nutrition from a single monocular RGB image.

## Problem Statement
Traditional dietary tracking requires manual data entry. Computer vision can automate this, but 3D volume estimation from a 2D image suffers from absolute scale ambiguity (a small plate close to the camera looks identical to a large plate far away).

## Architecture Topology
We enforce a strict microservice split to ensure GPU-bound ML inference does not block fast HTTP API routing.

```mermaid
graph TD
    Client[Client App] -->|POST /upload-image| API[Backend API :8000]
    API -->|Proxy| Worker[Vision Worker :8001]

    subgraph Vision Pipeline
        Worker -->|1. Prompt| Gemma[Gemma VLM: Food ID & Scale]
        Worker -->|2. Detect| DINO[Grounding DINO]
        Worker -->|3. Segment| SAM2[SAM2 Masks]
        Worker -->|4. Depth| MoGe2[MoGe-2 3D Depth]
    end

    Worker -->|5. Volume Math| API
    API -->|6. Nutrition Query| FatSecret[FatSecret API]
    API -->|7. Final JSON| Client
```

## Nutrition Provider Reliability

The nutrition module integrates with the FatSecret Platform API through
`backend/app/modules/nutrition/providers/fatsecret_client.py`. The provider
adapter owns OAuth token caching, HTTP handling, provider payload validation,
and conversion into ActualPlate's internal nutrition contract.

- OAuth client-credentials tokens are cached in process memory and refreshed
  before their reported expiry. Concurrent refreshes in one process share a
  lock; this cache is not distributed across application workers.
- If an API request receives HTTP 401 or FatSecret's OAuth invalid-token error,
  the rejected cached token is invalidated and the request is retried once.
  Rate limits and other HTTP/provider failures are not automatically retried.
- Provider failures use stable error codes and safe messages. Raw provider
  response bodies and provider error messages are not returned to clients.
- Reference serving mass is normalized to grams. Gram values are used directly;
  ounce values are converted using the standard avoirdupois conversion.
  Millilitre servings are not treated as grams because volume-to-mass conversion
  requires a food-specific density. A record without a mass-based serving is
  rejected rather than assigned a fabricated weight.
- Standalone nutrition searches use `GET /nutrition/search?food=...`. The
  application normalizes and validates the food-name query before calling the
  provider, then returns the validated reference-serving nutrition without
  scaling it to an estimated image portion.
- Image analysis uses the same `scale_nutrition_to_mass()` function, supplying
  the estimated food mass from volume and density. Invalid provider servings or
  nutrient values are rejected before a result can reach meal aggregation.
- Meal aggregation validates every nutrient as non-negative and finite and
  includes sodium in the totals. Invalid records fail aggregation rather than
  silently corrupting meal totals.
- Provider failures are logged with structured, safe error codes and mapped to
  controlled HTTP errors on the standalone search route. Image-analysis
  enrichment keeps valid results from other detected foods and records each
  provider failure using structured logs.

## Operational Boundaries

The integration uses the credentials `FATSECRET_CLIENT_ID` and
`FATSECRET_CLIENT_SECRET`. These values must be supplied through the runtime
environment and must not be committed to the repository. Provider availability,
rate limits, account permissions, and the quality of catalogue serving data
remain external dependencies.
