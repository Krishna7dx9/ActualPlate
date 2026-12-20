# ActualPlate Documentation

Welcome to the engineering documentation for ActualPlate. This directory contains the architectural blueprints, decision records, and operational guides for the AI Food Volume Estimation system.

## Navigation
- [System Overview](architecture/system-overview.md): High-level architecture and microservice boundaries.
- [Inference Pipeline](architecture/inference-pipeline.md): Model-stage boundaries, contracts, execution order, and concurrency policy.
- [Architecture Decisions](decisions/): ADRs explaining critical technical pivots.
- [Vision Service Authentication](integrations/vision-service-authentication.md): Mandatory Backend-to-Vision-Service token configuration and request contract.
- [Vision Service Request Validation](integrations/vision-service-request-validation.md): Supported image formats, resource limits, and inference request validation.
- [Known Limitations](KNOWN_LIMITATIONS.md): Honest assessment of ML accuracy bounds.
- [Deployment Guide](DEPLOYMENT.md): How to run the system locally and in the cloud.
