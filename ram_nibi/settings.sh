# Run all commands from ram_nibi/. Configure these defaults before the pilot.
# Export the base name of your Nibi allocation before submitting (the launcher appends _cpu or _gpu).
: "${RAM_MIG:=h100_1g.10gb}"                 # one NVIDIA MIG
: "${RAM_BATCH:=16}"                         # freeze after the overfit check
: "${RAM_WORKERS:=0}"                       # token caches are memory mapped
: "${RAM_EPOCHS:=50}"
: "${RAM_TRAIN_TIME:=02:00:00}"              # adjust from pilot epoch times
: "${RAM_PY_MODULE:=python/3.11.5}"
: "${RAM_EXTRA_MODULES:=}"                    # e.g. site-recommended scipy-stack/version
: "${RAM_TORCH_SPEC:=torch>=2.5.1,<3}"
