#!/bin/bash
# Opens the project, activates its environment and starts JupyterLab (notebooks are in notebooks/).
cd "$(dirname "$0")/.." || { echo "Could not find the project folder"; exit 1; }
source .venv/bin/activate
jupyter lab
