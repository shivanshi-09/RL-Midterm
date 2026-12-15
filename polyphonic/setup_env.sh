#! /bin/bash
# Create the isolated "polyphonic" conda env (Python 3.11 + uv), then install the
# pinned requirements into it with that env's uv. Nothing goes into base or ~/.local.
set -euo pipefail
cd "$(dirname "$0")"

source /Datastorage/apps/codes/anaconda3-2022.5/etc/profile.d/conda.sh
if ! conda env list | grep -qE '^polyphonic\s'; then
    conda create -y -n polyphonic -c conda-forge --override-channels python=3.11 uv
fi
ENV_PREFIX=$(conda env list | awk '$1 == "polyphonic" {print $NF}')
export PYTHONNOUSERSITE=1
"$ENV_PREFIX/bin/uv" pip install --python "$ENV_PREFIX/bin/python" -r requirements.txt
"$ENV_PREFIX/bin/python" -c "import sys, torch, numpy, mido; from importlib.metadata import version; print(sys.version.split()[0], torch.__version__, numpy.__version__, version('mido'))"
