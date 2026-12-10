# Feral — Local Autonomous Software Engineering & Research Studio (`Qwen3.5-9B` + GRPO DoRA)

**Feral** is a local autonomous software engineering, debugging, and live web research agent built on `unsloth/Qwen3.5-9B-Base` for Windows 11 (`PowerShell`) and NVIDIA Blackwell GPUs (`GeForce RTX 5070 Ti 16 GB VRAM`, `sm_120`). It combines representation engineering, mistake-masked Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO) with verifiable execution rewards, multi-layer SVD refusal-subspace steering, a 4-server Model Context Protocol (MCP) host, self-healing reliability watchdogs, an OpenAI-compatible `/v1` server, and an **Obsidian & Ember Desktop Studio UI**.

---

## Quick Start — Launch Feral From Any Terminal

```powershell
# Launch Feral Studio (http://127.0.0.1:8765) and open browser:
feral

# Launch (or hot-switch) Feral Studio directly in your current project folder:
feral --here
feral -w "E:\path\to\your\repo"

# Check live server health, GPU/VRAM telemetry, active workspace, and saved threads:
feral status

# Interactive multi-turn terminal REPL (supports /slash commands and @file mentions):
feral chat

# Run a one-shot prompt or slash command directly from PowerShell:
feral "Explain how @src/checkout.py calculates totals"
feral "/research Python asyncio TaskGroup"

# Instant UI-only preview without loading 9B GPU weights:
feral --no-llm
```

### Connect VS Code (Cline / Continue.dev), Cursor, or OpenAI SDK

While Feral Studio is running, it exposes a drop-in **OpenAI-compatible `/v1` API** (`GET /v1/models` and `POST /v1/chat/completions` with both JSON and Server-Sent Events streaming + client-disconnect abort):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="feral-local")
resp = client.chat.completions.create(
    model="Feral-Qwen3.5-9B-GRPO-DoRA",
    messages=[{"role": "user", "content": "Write a thread-safe LRU cache in Python."}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Studio Quality-of-Life Features

- **Persistent Multi-Thread Chat History (`session_store.py`)** — All conversations persist automatically in SQLite WAL (`outputs/command_center_sessions.sqlite`). Switch threads in the left rail, auto-title from your first prompt, double-click to rename, pin favorites (`★`), or export any conversation as clean GitHub-Flavored Markdown (`.md`).
- **`@file` Workspace Mentions & Drag-and-Drop Attachments** — Type `@` in the chat composer (or press `@ File`) to fuzzy-search workspace files and inject line-numbered code context directly into the prompt, or drag-and-drop / attach local `.py`, `.ts`, `.js`, `.md`, `.json`, and `.log` files onto the composer.
- **Live Stop, Regenerate, Inline Edit & Voice (STT / TTS)** — Halt GPU token generation mid-stream within 1 token via `AbortableAgentStoppingCriteria` (`Stop` button or `Esc`), regenerate the last reply, edit & rewind earlier user prompts inline, dictate hands-free via microphone Speech-to-Text, or read assistant replies aloud.
- **`Ctrl+K` Global Command Palette** — Jump across threads, workspace files (`@file`), Studio tabs, and all 16 `/` slash commands from the keyboard.
- **Resilient Tool-Call Self-Healing** — Progressive JSON/XML `<tool_call>` repair handles fenced blocks, Windows path backslashes, Python literals, and automatic 1-turn schema self-correction, plus instant `</tool_call>` boundary stopping.
- **16 `/` Slash Commands** — `/research` (live DuckDuckGo/JSON web search + page crawl + `1280x800` Chrome screenshot + GPU synthesis), `/think`, `/fast`, `/fix`, `/map`, `/run`, `/kb`, `/agent`, `/new`, `/export`, `/workspace`, `/compact`, `/steer`, `/model`, `/rollback`, and `/clear`.

---

## Architecture Overview (Phases 0–8)

### Phase 0 & Phase 1 — Representation Engineering & Residual Stream Mechanics
- **`inspect_residual_stream.py`** — Hooks into `model.model.layers` (`[0, 15, 31]`) to measure 4,096-dim residual stream hidden states and L2 norm growth.
- **`collect_refusal_vector.py` & `test_orthogonal_projection.py`** — Extracts normalized contrast vectors at the `<|im_start|>assistant` boundary and applies orthogonal projection across layers `14..19`.
- **`test_agent_brain.py`** — Baseline ReAct loop using `<think>...</think>` reasoning and `<tool_call>` JSON execution.

### Phase 2 — Execution-Verified Trajectory Distillation & Mistake Masking
- **`feral_core.py`** — Shared sandbox, `SYSTEM_FERAL` prompt, 7-tool Feral Apex Toolchain (`run_powershell`, `read_file_lines`, `apply_diff_patch`, `write_file`, `ast_repo_map`, `web_research`, `spawn_subagent`), and completion/mistake-masked (`-100`) tokenizer.
- **`distill_verified_traces.py`, `expand_feral_arsenal_dataset.py`, `validate_curriculum_dataset.py`** — Generates and audits `120` execution-verified multi-turn trajectories (`train.jsonl` `100` rows, `val.jsonl` `20` rows).

### Phase 3 & Phase 4 — Rank-32 DoRA SFT, Verifiable-Reward GRPO & GGUF Export
- **`setup_dora_model.py` & `train_sft_agent.py`** — Trains rank-32 DoRA (`use_dora=True`, `lora_alpha=64`) across all `200` linear projections (`val_loss = 0.5101`, `100%` held-out pass rate in `eval_sft_agent.py`).
- **`grpo_reward_sandbox.py` & `train_grpo_agent.py`** — 5-part execution reward sandbox (`max +4.00`) and online GRPO training ($G=4$ rollouts $\times 8$ tasks), improving unit-test pass rate from `87.5%` (`+3.5312`) to **`100.0%` (`+4.0000`)**.
- **`export_gguf.py`** — Fuses DoRA magnitude-direction weights on `cuda:0`, exports `outputs/feral-qwen3.5-9b-grpo-q4_k_m.gguf` (`3,964.0 MiB`, `3.33x` compression), and caches `dora_weight_norms.safetensors` for a **`7.29x` inference speedup** (`1.93 -> 14.10 tok/s`).

### Phase 5 — Feral Autonomous Core Engine & 4-Server MCP Host
- **`feral_llm_client.py`** — Production inference client (`7,642.9 MiB` VRAM, `13.5–14.1 tok/s` streaming via `TextIteratorStreamer`, `AbortableAgentStoppingCriteria`, and resilient tool-call JSON/XML repair).
- **`mcp_terminal_server.py`** — Stateful persistent PowerShell session (`cwd` & `$env:` preserved across turns) with watchdog process-tree kill & auto-respawn.
- **`mcp_code_editor.py`** — `ast_repo_map`, `read_file_lines`, `apply_diff_patch`, and `write_file` with pre-commit `ast.parse` syntax guard and patch rollback ledger.
- **`mcp_browser_vision.py`** — Live multi-provider web search (`search_live_web`), `BeautifulSoup` HTML-to-Markdown crawler, SearXNG API integration, and Windows 11 Headless Chromium (`1280x800` PNG) vision capture.
- **`mcp_subagent_worker.py` & `test_feral_core.py`** — Isolated `spawn_subagent` worker (`10.74x` context compression, `0 MiB` extra model VRAM) and unified `FeralMCPHost`.

### Phase 6 — Self-Healing Reliability Systems
- **`dag_orchestrator.py`** — Persistent SQLite WAL Hierarchical Task DAG with DFS cycle guard, strike-counted retry, and crash recovery.
- **`context_compactor.py`** — Auto-compacts conversation history (`-50.6%` token reduction), pins working memory to `AGENT_STATE.md`, and powers the 384-dim ChromaDB/SQLite `LocalVectorKnowledgeBase` (`.txt`, `.md`, `.pdf`).
- **`git_time_travel.py`** — Automatic `[GREEN]` Git checkpoints and 3-strike `git reset --hard` rollback.
- **`loop_watchdog.py`** — Canonical SHA-256 tool-call fingerprinting that blocks `A -> A` and `A -> B -> A -> B` loops and escalates sampling temperature (`0.00 -> 0.45`).

### Phase 7 — Obsidian & Ember Desktop Studio (`server_command_center.py`, `session_store.py`, `ui/`)
1. **Chat Hub & Context Panel** — Multi-thread SQLite persistence, inline browser screenshots, GFM tables & syntax-highlighted code blocks, `@file` mentions, file attachments, Stop/Regenerate/Edit/TTS toolbar, `Ctrl+K` palette, and right-hand Context & tuning drawer.
2. **Autonomous Agents Board & Task DAG** — Drag-and-drop grid cards with `Idle` / `Running` / `Paused` controls, rolling console logs, and SQLite Task DAG.
3. **Knowledge Base & Vector Storage UI** — Drag-and-drop `.txt`, `.md`, `.pdf` ingestion into 384-dim cosine vector collections with live embedding progress bars.
4. **Integrations Panel & Hardware Telemetry** — Toggles for SearXNG, local IMAP/SMTP email, CalDAV calendar sync, Phase 6 watchdogs, and live RTX 5070 Ti telemetry.
5. **Developer Workbenches** — Unified Diff Ledger with 1-click rollback, Git Time-Travel timeline, stateful PowerShell terminal, and Live Headless Chromium Vision Feed.

### Phase 8 — Multi-Layer Biprojected SVD Refusal Subspace Steering
- **`refusal_eval.py` & `build_overrefusal_dataset.py`** — Pulls the `250`-prompt safe subset from GitHub (`paul-rottger/xstest`) plus `OR-Bench`-style technical/sysadmin trigger pairs into disjoint calibration and holdout benchmarks.
- **`extract_refusal_subspace.py`** — Sweeps `Qwen3.5-9B` layers `8..27`, computing Gram-Schmidt harmless-biprojected Top-3 SVD refusal cones (`L10 SNR = 145.34`, orthonormality error `5.96e-07`, harmless overlap `4.10e-08`).
- **`norm_preserving_steering.py` & `benchmark_refusal_reduction.py`** — Applies asymmetric cone projection with exact FP32 L2 norm restoration (`1.65e-07` drift) and opener logit damping inside `FeralLLMClient` (tunable via `/steer [0.0–2.0]`), reducing held-out false refusals to **`0.0%`** while keeping `<tool_call>` accuracy at **`100.0%`** (`13.12 tok/s`).

---

## License

This project is licensed under the [MIT License](LICENSE).
