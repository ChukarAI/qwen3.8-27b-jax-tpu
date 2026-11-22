# 07 — Reference Attempt v2: torchaudio/torch ABI Failure

Kernel `gerahoun/qwen38-4k-ref`, version 2 (CPU, TPU VM host). Pushed
2026-11-19 after API recovery; reached ERROR. **No reference logits/hidden
produced** — crash before forward, same constructor line as v1. Logs:
`<USER>/AppData/Local/Temp/p1ref_v2_logs.txt` (359 entries;
traceback at entries [218]–[253]).

## What changed vs v1 (and worked)

Setup cell added `torchvision==0.25.0` to the CPU-index pip line plus an early
`import torchvision.ops` check. Result:

```
Successfully installed torch-2.10.0+cpu torchvision-0.25.0+cpu
ENV torch 2.10.0+cpu transformers 5.16.1 safetensors 0.8.0 torchvision 0.25.0+cpu
```

The torchvision::nms crash was gone. Bundle/dependency checks passed, stub
report saved, `snapshot_download` 29/29 files in **24:53** (faster than v1's
52 min — VPN stable), tokenizer/index/config/generation_config hash asserts
passed.

## What failed

Again `run_4k_reference.py:245` → `m32_streamed_ref.py:78` lazy import of
`transformers.models.qwen3_5.modeling_qwen3_5` — but this time through a
**different** transformers sub-chain that imports **torchaudio**.

## Why

Base-image torchaudio 2.8.0+cpu's `libtorchaudio.so` is compiled against the
torch 2.8.0 C++ ABI. Under torch 2.10.0+cpu it fails to load with an undefined
symbol (`c10::SymInt::sym_ne(c10::SymInt const&)` mangled
`_ZNK3c106SymInt6sym_neERKS0_`). transformers 5.16.1 imports torchaudio via
`modeling_layers → processing_utils → audio_utils`.

## Evidence — exact traceback

```
Traceback (most recent call last):
  File ".../torch/_ops.py", line 1442, in load_library
    ctypes.CDLL(path)
  File ".../ctypes/__init__.py", line 379, in __init__
    self._handle = _dlopen(self._name, mode)
OSError: /usr/local/lib/python3.12/site-packages/torchaudio/lib/libtorchaudio.so:
  undefined symbol: _ZNK3c106SymInt6sym_neERKS0_

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/tmp/p1/4k_harness/run_4k_reference.py", line 314, in <module>
    main(args, report, save)
  File "/tmp/p1/4k_harness/run_4k_reference.py", line 245, in main
    ref = StreamedQwen35Ref(dest, str(index), verbose=True)
  File "/tmp/p1/4k_harness/reference_bundle/m32_streamed_ref.py", line 78, in __init__
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
  File ".../transformers/models/qwen3_5/modeling_qwen3_5.py", line 39, in <module>
    from ...modeling_layers import (
  File ".../transformers/modeling_layers.py", line 37, in <module>
    from .processing_utils import Unpack
  File ".../transformers/processing_utils.py", line 38, in <module>
    from .audio_utils import AudioInput, load_audio, make_list_of_audio
  File ".../transformers/audio_utils.py", line 58, in <module>
    import torchaudio
  File ".../torchaudio/__init__.py", line 4, in <module>
    from . import _extension
  File ".../torchaudio/_extension/__init__.py", line 38, in <module>
    _load_lib("libtorchaudio")
  File ".../torchaudio/_extension/utils.py", line 60, in _load_lib
    torch.ops.load_library(path)
  File ".../torch/_ops.py", line 1444, in load_library
    raise OSError(f"Could not load this library: {path}") from e
OSError: Could not load this library:
  /usr/local/lib/python3.12/site-packages/torchaudio/lib/libtorchaudio.so
```

Exit 1 (`CalledProcessError`), notebook cell In[3].

## What was ruled out

OOM, disk, network, checkpoint integrity, numerics, and torchvision (fixed and
verified). Same failure *class* as v1, second library.

## Diagnosis error (owned)

The v1 report stated torchaudio was "unused by the reference import chain."
That was incorrect: transformers imports it via `processing_utils →
audio_utils`, a different path than torchvision's loss/image chain. Both
torch-ABI-linked libraries needed pinning from the start.

## Fix (applied in v3)

- Add `torchaudio==2.10.0` to the same CPU-index pip line (official pairing for
  torch 2.10.0). Wheel verified:
  `torchaudio-2.10.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`
  (sha256 `502b19a5bd0ef8fc97adf06c24146c5e2b94bc3c43b768174407c031cd21c3a5`).
- Add an early `from transformers.models.qwen3_5 import modeling_qwen3_5`
  check in the setup cell so any *remaining* ABI/import issue fails in seconds,
  before the ~25-minute weight download.

Setup-cell-only; bootstrap/run/report cells and metadata byte-identical to the
pushed v2 (verified by diff against `kaggle kernels pull`). See
[08](08_reference_v3_success.md) for the successful result.