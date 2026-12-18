"""GNM Live: real-time GNM head tracking server."""

import os

# JAX preallocates 75% of the GPU by default, leaving too little for the TensorRT engines. The fitter needs little
# memory, so allocate on demand instead (set XLA_PYTHON_CLIENT_PREALLOCATE=true to override).
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
# Quieter logs from TensorFlow, which is imported by some GNM dependencies.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
