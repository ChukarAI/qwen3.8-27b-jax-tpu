# 06 — Reference Attempt v1: torchvision/torch ABI Failure

Kernel `gerahoun/qwen38-4k-ref`, version 1 (CPU, TPU VM host). Reached ERROR
2026-11-17. **No reference logits/hidden produced** — crash before any forward
pass (at most a pre-download stub report). Logs:
`Temp/p1ref_logs2.txt` (+`_head`/`_extract`), `p1ref_tb.txt`, `p1ref_mid.txt`
(since deleted by Temp cleanup; traceback preserved below).

## What failed

`run_4k_reference.py:245` — `ref = StreamedQwen35Ref(dest, str(index),
verbose=True)` — the constructor's lazy import of the official HF Qwen3_5
modeling module.

## Why

The Kaggle base image ships torchvision 0.23.0+cpu, whose C++ ops are compiled
against torch 2.8.0. The setup cell installed torch 2.10.0+cpu (required by the
harness pin). transformers 5.16.1 unconditionally imports torchvision through
its loss / object-detection chain; torchvision's fake-op registration for
`torchvision::nms` fails because the op library was built for a different torch
ABI.

## Evidence — pip conflict warnings (setup cell)

```
ERROR: pip's dependency resolver does not currently take into account all the
packages that are installed. This behaviour is the source of the following
dependency conflicts.
torchaudio 2.8.0+cpu requires torch==2.8.0, but you have torch 2.10.0+cpu which is incompatible.
torchvision 0.23.0+cpu requires torch==2.8.0, but you have torch 2.10.0+cpu which is incompatible.
```

Environment after setup: `ENV torch 2.10.0+cpu transformers 5.16.1
safetensors 0.8.0` (tokenizers 0.23.3).

## Evidence — exact traceback

```
Traceback (most recent call last):
  File "/tmp/p1/4k_harness/run_4k_reference.py", line 314, in <module>
    main(args, report, save)
  File "/tmp/p1/4k_harness/run_4k_reference.py", line 245, in main
    ref = StreamedQwen35Ref(dest, str(index), verbose=True)
  File "/tmp/p1/4k_harness/reference_bundle/m32_streamed_ref.py", line 78, in __init__
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
  File ".../transformers/models/qwen3_5/modeling_qwen3_5.py", line 39, in <module>
    from ...modeling_layers import (
  File ".../transformers/modeling_layers.py", line 35, in <module>
    from .modeling_utils import LoadStateDictConfig, PreTrainedModel, _get_resolved_checkpoint_files
  File ".../transformers/modeling_utils.py", line 88, in <module>
    from .loss.loss_utils import LOSS_MAPPING
  File ".../transformers/loss/loss_utils.py", line 20, in <module>
    from .loss_d_fine import DFineForObjectDetectionLoss
  File ".../transformers/loss/loss_d_fine.py", line 21, in <module>
    from .loss_for_object_detection import box_iou
  File ".../transformers/loss/loss_for_object_detection.py", line 31, in <module>
    from transformers.image_transforms import center_to_corners_format
  File ".../transformers/image_transforms.py", line 22, in <module>
    from .image_utils import (
  File ".../transformers/image_utils.py", line 54, in <module>
    from torchvision.io import ImageReadMode, decode_image
  File ".../torchvision/__init__.py", line 10, in <module>
    from torchvision import _meta_registrations, datasets, io, models, ops, transforms, utils
  File ".../torchvision/_meta_registrations.py", line 163, in <module>
    @torch.library.register_fake("torchvision::nms")
RuntimeError: operator torchvision::nms does not exist
```

Exit 1 (`CalledProcessError`).

## What was tested / succeeded before the crash

- Mount discovery OK (`/kaggle/input/datasets/gerahoun/qwen38-4k-harness`).
- pip torch 2.10.0+cpu, transformers 5.16.1, safetensors 0.8.0, tokenizers
  0.23.3 installed.
- Reference bundle hash verification + dependency/version checks passed.
- Stub report saved.
- `snapshot_download` 29/29 files in **52 min**.
- Tokenizer / index / config / generation_config SHA-256 asserts passed.
- Crash at the `StreamedQwen35Ref` constructor (line 245), before forward.

## What was ruled out

Not OOM, not disk, not network, not checkpoint integrity, not numerics, not
the TPU port. Pure Python environment ABI mismatch.

## Fix (applied in v2)

Add `torchvision==0.25.0` to the same CPU-index pip line (the official pairing
for torch 2.10.0). Wheel verified to exist:
`torchvision-0.25.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`. Setup-cell-only;
no numerical code change; CPU only.

**Missed at the time:** torchaudio 2.8.0+cpu has the identical ABI problem and
is *also* imported by transformers (via a different chain). The claim that
torchaudio was "unused by the reference import chain" was wrong and led to the
v2 failure (see [07](07_reference_v2_torchaudio_failure.md)).