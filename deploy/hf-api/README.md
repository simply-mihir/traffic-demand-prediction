---
title: Traffic Demand API
emoji: 🚦
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Traffic demand forecasts with 80% intervals and TreeSHAP
---

FastAPI service for the [traffic-demand-prediction](https://github.com/simply-mihir/traffic-demand-prediction)
project. It serves `/predict`, `/predict/batch`, `/city/snapshot`, `/diagnostics`, the interactive
`/docs`, and the Corridor web console at `/console/`.
