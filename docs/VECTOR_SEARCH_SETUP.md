# Vector search environment (Checkpoint 5.1)

Verified on 2026-11-29: Windows 11, Python 3.14.10, uv. No Docker, WSL, PyTorch or CUDA. CPU inference only.

## Installed versions

| Component | Version | Source |
|---|---|---|
| fastembed | 0.9.1 | PyPI (pure Python wheel) |
| onnxruntime | 1.32.0 | PyPI, `cp314-win_amd64` wheel; providers: `CPUExecutionProvider` (`AzureExecutionProvider` is listed but unused) |
| qdrant-client | 1.20.0 | PyPI |
| tokenizers | 0.23.3 | PyPI (FastEmbed dependency) |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dims, MIT | FastEmbed's official source for this model: the Hugging Face repo `Qdrant/bge-small-en-v1.5-onnx-Q`, snapshot `aa8f8b06…`, file `model_optimized.onnx` (about 65 MB) |
| Qdrant server | 1.20.2 (build `23065a0b`) | GitHub release `qdrant-x86_64-pc-windows-msvc.zip`, sha256 `7a5290b9…2718b32`, matching the digest GitHub publishes |
| Qdrant Web UI | v0.2.21 | GitHub release `qdrant-web-ui` `dist-qdrant.zip`, sha256 `04394a5e…88a63`, matching the published digest |

Notes on these components:
- **Model files:** the ONNX file is FastEmbed's optimized, quantized export of the BAAI model. FastEmbed downloads it for `BAAI/bge-small-en-v1.5`.
- **Web UI:** the Windows server zip contains only `qdrant.exe`. The dashboard was installed the way Qdrant's own `tools/sync-web-ui.sh` does it:
  - the latest UI release, which was published three days before server 1.20.2
  - plus `openapi.json` from the v1.20.2 tag

## Locations (outside Git)

Everything lives under `C:\Users\Dmitry\.ledgerwizard\`:

```
models\fastembed\          FastEmbed / Hugging Face cache (model files)
qdrant\v1.20.2\qdrant.exe  server binary
qdrant\v1.20.2\static\     Web UI assets + openapi.json
qdrant\config.yaml         local configuration (below)
qdrant\storage\            persistent collections
qdrant\snapshots\          snapshots
qdrant\downloads\          original release archives
qdrant\qdrant.log          server log
```

**Why not `%LOCALAPPDATA%`:** Claude Desktop runs as a packaged Windows app, so files it writes under `%LOCALAPPDATA%` are redirected to `AppData\Local\Packages\Claude_…\LocalCache`. Other programs, such as PyCharm or a normal terminal, can't see them there. The home folder is not redirected.

## Qdrant configuration and startup

`config.yaml` (see the file for full contents):
- binds to `127.0.0.1` only, with REST on 6333 and gRPC on 6334
- persistent `storage_path` and `snapshots_path`
- static dashboard content enabled
- `telemetry_disabled: true`

Start the server **from the qdrant folder**. Qdrant writes a `.qdrant-initialized` marker into its working directory.

```powershell
cd C:\Users\Dmitry\.ledgerwizard\qdrant
.\v1.20.2\qdrant.exe --config-path config.yaml
```

Endpoints:
- REST API: http://127.0.0.1:6333
- Health check: http://127.0.0.1:6333/healthz
- Dashboard: http://localhost:6333/dashboard

Stop the server with Ctrl+C in that terminal.

Expected startup warnings that are harmless:
- `Config file not found: config/config`: built-in defaults are used and `config.yaml` overrides them.
- `Filesystem type check is not supported on this platform`

## Verification results (5.1)

**Embeddings:**
- **Inference:** the model loads in about 4 s, including the first download, and runs on `CPUExecutionProvider` only. Five short passages embed in about 0.02–0.03 s.
- **Vectors:** shape (5, 384), float32, every vector L2-normalized (norm 1.000000), so cosine similarity equals the dot product.
- **Related vs unrelated text:**
  - invoice vs its bank payment line: 0.641
  - invoice vs a quote: 0.632
  - invoice vs unrelated weather text: 0.395
- **Query vs passage:** in FastEmbed 0.9.1, `query_embed` and `passage_embed` give identical vectors for this model; FastEmbed adds no prefix.
  - The BGE model card's optional query instruction ("Represent this sentence for searching relevant passages: ") lowered all similarity scores slightly (about 0.04) and left the ranking unchanged.
  - A recall comparison is left to 5.2.
- **Token limit:** the tokenizer truncates at 512 tokens, silently on the right. Chunking in 5.2 must stay below this limit.

**Qdrant:**
- `GET /` reports version 1.20.2. `/healthz` and `/readyz` pass. The dashboard returns HTTP 200 and renders.
- `netstat` shows 6333 and 6334 listening on `127.0.0.1` only.
- **Python client round trip:**
  1. created a temporary collection (384-dim, cosine)
  2. upserted 4 real embeddings with `scenario_id` and `doc_id` payloads
  3. queried with no filter: about 17 ms, top 3 results
  4. queried with a `scenario_id` filter: only that scenario's document returned
  5. deleted the collection; no collections remained
