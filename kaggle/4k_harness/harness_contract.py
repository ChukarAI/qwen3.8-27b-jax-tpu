"""Single source of truth for 4K harness record sets and gate thresholds.

The stage identifiers mirror exactly what run_4k_tpu.py emits: one after load,
one after prefill, one after each 256-position lm_head chunk, and one after each
decode step. The compile identifiers mirror the three CompileBudget.compile()
calls in execution order.

HBM_GATE_BYTES is 15.5 decimal GB (not GiB). The gate is strict:
max_peak_bytes < HBM_GATE_BYTES, so exactly-at-threshold fails.
"""

LENGTH = 4096
CHUNK = 256
VOCAB = 248320
DECODE_STEPS = 8
EXPECTED_DECODE_TRACES = 1
EXPECTED_DEVICES = 8
COMPILE_BUDGET_S = 1200.0

HBM_GATE_BYTES = 15_500_000_000
HBM_GATE_LABEL = '15.5 GB (15_500_000_000 bytes)'

EXPECTED_STAGES = (
    'after_load',
    'after_prefill',
    *(f'after_lm_head_chunk_{start}' for start in range(0, LENGTH, CHUNK)),
    *(f'after_decode_step_{step}' for step in range(DECODE_STEPS)),
)

EXPECTED_COMPILES = (
    'prefill_4096_hidden_cache',
    'lm_head_chunk_256',
    'decode_step_capacity_4128',
)
