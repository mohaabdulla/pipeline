#!/usr/bin/env bash

set -euo pipefail

python3 -m venv ex00
source ex00/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Virtual environment created at ./ex00"
echo "Activate it with: source ex00/bin/activate"
