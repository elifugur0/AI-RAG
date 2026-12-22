#!/bin/bash
cd "$(dirname "$0")"
venv_mac/bin/python tests/eval.py temel_cesitli --no-api --site --dataset bge_ft_v3 --file tests/questions_temel.json --split dev 2>&1 | tee tests/temel_cesitli.log
echo "BITTI" >> tests/temel_cesitli.log
