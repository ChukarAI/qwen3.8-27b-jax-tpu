# Reference bundle — partial manifest provenance

Byte-exact copies of the PyTorch reference modules used to prepare the 4K FP32
comparison.

- `m32_streamed_ref.py` — `d0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca`
- `reference_sequence.py` — `e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2`
- `source_manifest.json` — `b0743def8dd01e5673822898aa3e1421ff77da1f71cfcbe6409d260f857067f7`

The manifest names Git commit `34867333a6cc77f9fd7eb13fd0897bc17ac56a52`,
which is not available in local Git object storage. Provenance is therefore
`PARTIAL_MANIFEST_PINNED`: authenticity rests on the complete SHA-256 values
recorded in `source_manifest.json` and `bundle_manifest.json`, not on a
verifiable Git commit.

Do not edit these files. `run_4k_reference.py` verifies every hash and scans
imports before adding the bundle to `sys.path` or importing either module.

Dependencies: torch 2.10.0, transformers 5.16.1, safetensors (version not pinned
by the origin manifest). No project-local imports are used.
