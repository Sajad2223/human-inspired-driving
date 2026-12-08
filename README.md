# Human-Inspired Driving

LLM-based driving experiments in a highway simulator. The project explores how language-model decisions can use traffic observations, past failures, reflective planning and action filters.

## Implementations

| Location | Focus |
| --- | --- |
| Repository root | Episode traces, failure-memory retrieval and driving analytics |
| `variants/safety-memory/` | Reflective planning, memory, action filtering and benchmark comparisons |
| `variants/long-tail/` | Long-tail traffic scenarios, action filtering and driving metrics |

Each implementation keeps its own configuration and dependencies so its original workflow remains easy to follow.

## Getting started

Use Python 3.10 in a dedicated virtual environment. From the implementation directory you want to run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.yaml config.yaml
```

Set your provider, supported model and local API credentials in `config.yaml`. Then run:

```sh
python HELLM.py
```

Model identifiers and provider settings follow the interfaces used by each implementation; update them for your account as needed. Runs may make paid API calls. Keep credentials and generated episode databases, videos and logs local.

## Project structure

`LLMDriver/` contains the planning agents and memory logic. `scenario/` defines the simulator interface. `analysis/` provides episode and failure-memory inspection for the root implementation. The variants include their own planners, scenario definitions and comparison scripts.

## Attribution

This project extends [DriveLikeAHuman](https://github.com/PJLab-ADG/DriveLikeAHuman), introduced by Daocheng Fu and coauthors in *Drive like a human: Rethinking autonomous driving with large language models* (2023, arXiv:2307.07162). The original license and source notices are retained. It also uses [highway-env](https://github.com/Farama-Foundation/HighwayEnv) and LangChain. The driving experiments run in simulation.
