# Plantify

**A smart plant pot that measures its own growing conditions, waters the plant on a machine-learning schedule and shows everything in a web dashboard.**

Semester project (SEP4) in Software Engineering at VIA University College, spring 2026, built by a multidisciplinary student team. This repository is a single snapshot of the code as it was handed in, with all five parts of the system side by side. The team's working repositories, with their full commit history, are in the [VIA-Plantify](https://github.com/VIA-Plantify) organisation.

<p align="center">
  <img src="docs/screenshots/dashboard.webp" alt="Plant dashboard with live sensor values around the pot" width="760">
</p>

<p align="center">
  <img src="docs/screenshots/pot.webp" alt="The finished smart pot" width="250">
  <img src="docs/screenshots/board.webp" alt="The sensor board" width="250">
  <img src="docs/screenshots/workbench.webp" alt="Firmware, pump and sensors on the bench" width="250">
</p>

## What it does

- **Smart pot.** A 3D-printed pot with sensors for temperature, air humidity, soil moisture and light, an ultrasonic water-level sensor and a pump.
- **Live dashboard.** Current readings around an animated pot, the plant's optimal values, the water level and a soil-humidity history, in Celsius or Fahrenheit.
- **ML-driven watering.** Once a day a model predicts how long to run the pump from recent readings, and the backend sends the command to the pot.
- **Plant recommendations.** A second model suggests plants that suit the same light, watering and climate conditions.
- **Easy, secure setup.** On first boot the pot hosts its own Wi-Fi setup page; users sign in with JWT-based authentication.

## How it fits together

```mermaid
flowchart LR
    pot["Smart pot<br/><sub>C on Arduino</sub>"] -- "MQTT<br/>readings / pump commands" --> bt[".NET business tier<br/><sub>REST API, MQTT service,<br/>daily watering job</sub>"]
    web["React frontend"] -- "REST + JWT" --> bt
    bt -- gRPC --> dt[".NET data tier<br/><sub>EF Core repositories</sub>"]
    bt -- "HTTP" --> ml["ML API<br/><sub>Python: pump time,<br/>plant recommender</sub>"]
    web -- "HTTP" --> ml
    ml -- gRPC --> dt
    dt --> db[("PostgreSQL")]
```

The tiers share typed contracts written in Protocol Buffers (`*.proto` in each tier). Every pot publishes on MQTT topics derived from its MAC address, one for sensor data and one for commands, so the backend always knows which plant a reading belongs to.

## Repository layout

| Folder | What it is | Stack | Team repository |
| --- | --- | --- | --- |
| [`iot/`](iot) | Firmware for the pot: sensor drivers, Wi-Fi setup portal, MQTT client, pump control | C, PlatformIO, ATmega2560 | [Plantify-IoT](https://github.com/VIA-Plantify/Plantify-IoT) |
| [`business-tier/`](business-tier) | REST API for the frontend, MQTT service, JWT sign-in, daily watering job | C# / .NET 10, ASP.NET Core, MQTTnet, gRPC | [Plantify-BusinessTier](https://github.com/VIA-Plantify/Plantify-BusinessTier) |
| [`data-tier/`](data-tier) | gRPC service with repositories for users, plants, readings and waterings | C# / .NET 10, EF Core, PostgreSQL | [Plantify-DataTier](https://github.com/VIA-Plantify/Plantify-DataTier) |
| [`machine-learning/`](machine-learning) | ML API: pump-time prediction and plant clustering, notebooks and data preparation | Python, FastAPI on Azure Functions, scikit-learn, XGBoost | [Plantify-MachineLearning](https://github.com/VIA-Plantify/Plantify-MachineLearning) |
| [`frontend/`](frontend) | Web dashboard | React 19, TypeScript, Vite | [Plantify-Frontend](https://github.com/VIA-Plantify/Plantify-Frontend) |
| [`docs/`](docs) | UML diagrams and screenshots | | |

Each folder keeps its original README, dev container and Docker Compose files. Start PostgreSQL and the data tier first, then the business tier, the ML API and the frontend (see `setup_dev.md` in the .NET tiers). The GitHub Actions workflows inside the folders are kept for reference and do not run from this repository.

## My part

Database design and the IoT side of the system:

- **Database around the pot.** Users, plants, sensor readings and waterings in PostgreSQL, with the plant's MAC address linking every reading and watering to its plant, managed with Entity Framework Core migrations.
- **One set of topics per pot.** The firmware builds JSON payloads that include the device's MAC address and publishes them on topics derived from it; failed publishes reconnect and retry.
- **Closing the loop in the backend.** The business tier listens for sensor messages, stores them as readings through the data tier and publishes timed pump commands back to the pot.

## Design documents

UML diagrams from the project report, drawn in Astah:

| | |
| --- | --- |
| [Domain model](docs/diagrams/domain-model.svg) | [Use cases](docs/diagrams/use-cases.svg) |
| [Database](docs/diagrams/database.svg) | [Communication between tiers](docs/diagrams/sequence-tiers.svg) |
| [Add a plant (sequence)](docs/diagrams/sequence-add-plant.svg) | [Login (sequence)](docs/diagrams/sequence-login.svg) |
| [Register (activity)](docs/diagrams/activity-register.svg) | [Classes: IoT](docs/diagrams/class-iot.svg) |
| [Classes: business tier](docs/diagrams/class-business-tier.svg) | [Classes: data tier](docs/diagrams/class-data-tier.svg) |

<p align="center">
  <img src="docs/diagrams/domain-model.svg" alt="Domain model" width="760">
</p>

## Status

Core monitoring and ML-driven watering were demonstrated at the exam. Historical charts were only partly implemented; alerts, misting and manual watering stayed as future work.

## Notes

- Credentials from the student setup (Wi-Fi, MQTT broker, JWT key) are replaced with placeholders such as `your-mqtt-password` and `replace-with-a-random-32-plus-char-key`. The database password in the Compose files is the local development default.
- The code was written by the whole Plantify team; see the [VIA-Plantify](https://github.com/VIA-Plantify) repositories for who wrote what. It is shared here as part of my portfolio, and no license is granted for reuse.
- More about the project: [portfolio page](https://tomasz-grzeskowiak.github.io/#/project/plantify).
