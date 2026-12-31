#!/usr/bin/env bash
set -ex
date -u
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-venv
python3 -m venv ~/venv
~/venv/bin/pip install -q -U pip
~/venv/bin/pip install vllm==0.36.0 pandas --extra-index-url https://download.pytorch.org/whl/cu130
~/venv/bin/vllm download-kernels || echo "download-kernels returned $?"
~/venv/bin/pip freeze > ~/idea609_r1/logs_r1/pip_freeze_setup.txt
~/venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
date -u
echo SETUP DONE
