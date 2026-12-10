"""
Phase 7, Step 1 - Feral Desktop Command Center FastAPI + WebSocket Backend (`server_command_center.py`)
=======================================================================================================
Unites all Phase 5 & Phase 6 engines into a single real-time FastAPI + WebSocket backend powering
the Odysseus-inspired Feral Desktop Command Center UI:

  1. Module 1 — The Chat Interface (Main Hub) & Collapsible Right "Context Panel":
     - `/api/chat`, `/api/context`, `/ws` (real-time token streaming via `TextIteratorStreamer`,
       collapsible `<think>` trace, `<tool_call>` badges, system prompt editor, temperature slider,
       max tokens config, and local model selector).
  2. Module 2 — The Autonomous Agents Board & Hierarchical Task DAG:
     - `/api/agents/create`, `/api/agents/{id}/deploy`, `/api/agents/{id}/control`, `/api/agents/{id}/move`,
       `/api/dag/node` (grid-based agent cards with `Idle`, `Running`, `Paused` controls and rolling
       real-time `[THINK]` / `[TOOL]` / `[OBS]` console logs).
  3. Module 3 — Knowledge Base & Vector Storage UI (ChromaDB / SQLite Vector Store):
     - `/api/kb/collections`, `/api/kb/upload`, `/api/kb/query` (drag-and-drop `.txt`, `.md`, `.pdf`
       ingestion into Knowledge Clusters with live `0% -> 100%` embedding progress bars and 384-dim
       cosine similarity search).
  4. Module 4 — Integrations Panel, Hardware Cookbook & Developer Workbenches:
     - `/api/integrations` (toggles & endpoints for SearXNG web search, local IMAP/SMTP email,
       CalDAV calendar sync, and self-healing watchdogs), live RTX 5070 Ti GPU/VRAM telemetry,
       Unified Diff Ledger with 1-click patch/Git rollback, Persistent PowerShell terminal, and
       Live Headless Chromium Vision Feed.
"""
import argparse
import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from context_compactor import ContextCompactor, LocalVectorKnowledgeBase, build_minimal_pdf
from dag_orchestrator import DAGOrchestrator
from feral_core import ROOT, SYSTEM_FERAL
from feral_llm_client import (
    FeralLLMClient,
    GenerationConfigState,
    build_tool_repair_feedback,
    list_available_local_models,
    parse_feral_output,
)
from git_time_travel import GitCheckpoint, GitTimeTravelManager
from loop_watchdog import LoopWatchdog
from mcp_code_editor import MCPCodeEditorServer
from mcp_terminal_server import MCPTerminalServer
from session_store import DEFAULT_SESSIONS_DB, SessionStore
from test_feral_core import FeralMCPHost, seed_broken_checkout_repo

UI_DIR = ROOT / "ui"
SANDBOX_WORKSPACE = ROOT / "outputs" / "command_center_workspace"
DAG_DB_PATH = ROOT / "outputs" / "command_center_dag.sqlite"
KB_DB_PATH = ROOT / "outputs" / "command_center_kb.sqlite"
SESSIONS_DB_PATH = DEFAULT_SESSIONS_DB


# ============================================================================
# 1. Integrations Panel & Hardware-Aware Cookbook Models (Module 4)
# ============================================================================
@dataclass
class IntegrationsPanelState:
    """State for Module 4: The Odysseus-inspired Integrations & Extensions Panel."""
    # Web Search Providers (SearXNG + Headless Chromium Vision)
    searxng_enabled: bool = False
    searxng_endpoint: str = "http://localhost:8080/search"
    headless_browser_enabled: bool = True
    vision_screenshots_enabled: bool = True

    # Local Email Client (IMAP / SMTP Bridge)
    email_enabled: bool = False
    imap_host: str = "127.0.0.1"
    imap_port: int = 1143
    smtp_host: str = "127.0.0.1"
    smtp_port: int = 1025
    email_account: str = "feral-agent@localhost.local"

    # Calendar Sync (CalDAV / Local ICS)
    calendar_sync_enabled: bool = False
    caldav_endpoint: str = "http://localhost:5232/feral/calendar.ics"
    calendar_poll_minutes: int = 15

    # Phase 6 Self-Healing Reliability Engines
    loop_watchdog_enabled: bool = True
    git_time_travel_enabled: bool = True
    auto_compaction_enabled: bool = True


def get_hardware_cookbook_telemetry() -> Dict[str, Any]:
    """
    Queries live NVIDIA RTX 5070 Ti (`cuda:0`) telemetry via PyTorch + `nvidia-smi`
    and computes Hardware-Aware Cookbook recommendations for local model execution.
    """
    has_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    cap = torch.cuda.get_device_capability(0) if has_cuda else (0, 0)
    total_vram_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if has_cuda else 0.0
    alloc_vram_mib = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if has_cuda else 0.0
    reserved_vram_mib = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 1) if has_cuda else 0.0
    free_vram_mib = round(max(0.0, total_vram_mib - reserved_vram_mib), 1)

    gpu_util_pct = 0.0
    gpu_temp_c = 0.0
    gpu_power_w = 0.0
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            parts = [p.strip() for p in smi.stdout.splitlines()[0].split(",")]
            if len(parts) >= 3:
                gpu_util_pct = float(parts[0])
                gpu_temp_c = float(parts[1])
                gpu_power_w = float(parts[2])
    except Exception:
        pass

    gguf_path = ROOT / "outputs" / "feral-qwen3.5-9b-grpo-q4_k_m.gguf"
    gguf_size_mib = round(gguf_path.stat().st_size / (1024 ** 2), 1) if gguf_path.exists() else 3964.0

    return {
        "device_name": device_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}" if has_cuda else "cpu",
        "architecture": "NVIDIA Blackwell" if cap[0] >= 12 else "CUDA GPU",
        "total_vram_mib": total_vram_mib,
        "vram_allocated_mib": alloc_vram_mib,
        "vram_reserved_mib": reserved_vram_mib,
        "vram_free_mib": free_vram_mib,
        "vram_utilization_pct": round((alloc_vram_mib / max(total_vram_mib, 1.0)) * 100.0, 1),
        "gpu_core_utilization_pct": gpu_util_pct,
        "gpu_temp_celsius": gpu_temp_c,
        "gpu_power_watts": gpu_power_w,
        "cookbook_recommendations": {
            "active_precision_recipe": "4-bit NF4 + DoubleQuant + BF16 Compute + Fast DoRA Norm Fusion (7.29x speedup)",
            "max_safe_context_tokens": 8192,
            "compactor_trigger_tokens": 3072,
            "max_zero_vram_subagents": 4,
            "gguf_artifact": {
                "filename": gguf_path.name,
                "size_mib": gguf_size_mib,
                "quantization": "Q4_K_M + Q8_0 Sensitive Projections",
                "ready": gguf_path.exists(),
            },
        },
    }


# ============================================================================
# 2. Request / Payload Schemas
# ============================================================================
class ContextPanelUpdateRequest(BaseModel):
    model_id: Optional[str] = None
    system_prompt: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_new_tokens: Optional[int] = None
    steering_scale: Optional[float] = None


class ChatAttachment(BaseModel):
    filename: str
    content: str


class ChatRequest(BaseModel):
    message: str
    max_steps: int = 5
    reset_session: bool = False
    thinking_mode: Optional[str] = None  # "deep" | "fast" | None
    attachments: List[ChatAttachment] = []


class ChatRegenerateRequest(BaseModel):
    max_steps: int = 5
    thinking_mode: Optional[str] = None


class ChatEditRequest(BaseModel):
    entry_id: int
    message: str
    max_steps: int = 5
    thinking_mode: Optional[str] = None


class SessionCreateRequest(BaseModel):
    title: str = "New thread"


class SessionUpdateRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None


class WorkspaceSwitchRequest(BaseModel):
    path: str


class SlashToolRequest(BaseModel):
    name: str
    arguments: Dict[str, Any] = {}


class SlashExecuteRequest(BaseModel):
    command: str
    collection_id: str = "feral-core-specs"


class CreateAgentCardRequest(BaseModel):
    name: str
    goal: str
    grid_col: Optional[int] = None
    grid_row: Optional[int] = None


class AgentControlRequest(BaseModel):
    action: str  # "pause" | "resume"


class AgentMoveRequest(BaseModel):
    grid_col: int
    grid_row: int


class CreateDAGNodeRequest(BaseModel):
    mission_id: str = "mission-default"
    node_id: str
    title: str
    prompt: str
    assigned_agent: str = "Feral-Core"
    depends_on: List[str] = []
    priority: int = 10


class CreateKBCollectionRequest(BaseModel):
    collection_id: str
    name: str
    description: str = ""


class KBJsonUploadRequest(BaseModel):
    collection_id: str
    filename: str
    content_text: Optional[str] = None
    content_base64: Optional[str] = None


class KBQueryRequest(BaseModel):
    collection_id: str
    query: str
    top_k: int = 3


class IntegrationsUpdateRequest(BaseModel):
    searxng_enabled: Optional[bool] = None
    searxng_endpoint: Optional[str] = None
    headless_browser_enabled: Optional[bool] = None
    vision_screenshots_enabled: Optional[bool] = None
    email_enabled: Optional[bool] = None
    imap_host: Optional[str] = None
    imap_port: Optional[int] = None
    smtp_host: Optional[str] = None
    smtp_port: Optional[int] = None
    email_account: Optional[str] = None
    calendar_sync_enabled: Optional[bool] = None
    caldav_endpoint: Optional[str] = None
    calendar_poll_minutes: Optional[int] = None
    loop_watchdog_enabled: Optional[bool] = None
    git_time_travel_enabled: Optional[bool] = None
    auto_compaction_enabled: Optional[bool] = None


class TerminalCommandRequest(BaseModel):
    command: str


class VisionCaptureRequest(BaseModel):
    query: str = "local_preview"
    url: str = ""


class RollbackPatchRequest(BaseModel):
    patch_id: int


class RollbackGitRequest(BaseModel):
    checkpoint_id_or_sha: Any


# ============================================================================
# 3. Unified Command Center Orchestrator (`FeralCommandCenter`)
# ============================================================================
class FeralCommandCenter:
    """
    Central stateful controller for the Phase 7 Desktop Command Center UI.
    Coordinates `FeralMCPHost`, `DAGOrchestrator`, `ContextCompactor`,
    `LocalVectorKnowledgeBase`, `GitTimeTravelManager`, and `LoopWatchdog`.
    """

    def __init__(
        self,
        workspace_root: Path = SANDBOX_WORKSPACE,
        llm_client: Optional[FeralLLMClient] = None,
        load_llm: bool = True,
        sessions_db_path: Path = SESSIONS_DB_PATH,
    ):
        resolved_ws = Path(workspace_root).resolve()
        is_default_sandbox = resolved_ws == SANDBOX_WORKSPACE.resolve()
        sandbox_fresh_boot = is_default_sandbox and not resolved_ws.exists()

        self.workspace_root = resolved_ws
        if is_default_sandbox and (not self.workspace_root.exists() or not (self.workspace_root / "src").exists()):
            seed_broken_checkout_repo(self.workspace_root)
        else:
            self.workspace_root.mkdir(parents=True, exist_ok=True)

        self.host = FeralMCPHost(
            workspace_root=self.workspace_root,
            llm_client=llm_client,
            load_llm=load_llm,
        )
        self.integrations = IntegrationsPanelState()
        self.dag = DAGOrchestrator(db_path=DAG_DB_PATH)
        self.kb = LocalVectorKnowledgeBase(db_path=KB_DB_PATH, embedding_dim=384)
        self.compactor = ContextCompactor(
            workspace_root=self.workspace_root,
            max_context_tokens=4096,
            trigger_ratio=0.75,
            keep_recent_messages=4,
            token_counter=(
                (lambda txt: len(self.host.llm.tokenizer.encode(txt, add_special_tokens=False)))
                if self.host.llm is not None
                else None
            ),
        )
        self.time_travel = GitTimeTravelManager(workspace_root=self.workspace_root, max_strikes=3)
        self.watchdog = LoopWatchdog(
            repeat_threshold=2,
            base_temperature=0.0,
            bump_step=0.45,
        )

        self.active_mission_id = "mission-default"
        self._fallback_config = GenerationConfigState()
        self.sessions = SessionStore(db_path=sessions_db_path)

        init_sys = self._current_system_prompt()
        if sandbox_fresh_boot:
            active_sess = self.sessions.create_session(
                system_prompt=init_sys,
                workspace_root=str(self.workspace_root),
                activate=True,
            )
        else:
            active_sess = self.sessions.get_or_create_active_session(
                system_prompt=init_sys,
                workspace_root=str(self.workspace_root),
            )

        self.active_session_id: str = active_sess["session_id"]
        self.active_thinking_mode: Optional[str] = active_sess.get("thinking_mode")
        self.chat_messages: List[Dict[str, str]] = list(active_sess["chat_messages"]) or [
            {"role": "system", "content": init_sys}
        ]
        self.chat_ui_log: List[Dict[str, Any]] = list(active_sess["chat_ui_log"])
        self.is_generating: bool = False
        self._stop_requested: bool = False
        self._inference_lock = threading.Lock()
        self._ws_clients: Set[WebSocket] = set()
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None

        self._seed_initial_state()

    def _current_system_prompt(self) -> str:
        return self.host.llm.config_state.system_prompt if self.host.llm is not None else self._fallback_config.system_prompt

    def _persist_active_session(self) -> None:
        try:
            self.sessions.save_session_state(
                session_id=self.active_session_id,
                chat_messages=self.chat_messages,
                chat_ui_log=self.chat_ui_log,
                thinking_mode=self.active_thinking_mode,
                workspace_root=str(self.workspace_root),
            )
        except Exception:
            pass

    def _seed_initial_state(self) -> None:
        """Seeds initial checkpoints, Autonomous Agents Board cards, DAG nodes, and Vector Collections."""
        if not self.time_travel.checkpoints:
            if self.workspace_root != SANDBOX_WORKSPACE.resolve():
                sha, short = self.time_travel.get_head_sha()
                if sha:
                    self.time_travel._cp_counter = 1
                    self.time_travel.checkpoints.append(
                        GitCheckpoint(
                            checkpoint_id=1,
                            sha=sha,
                            short_sha=short,
                            label="Existing repository HEAD",
                            verified_green=True,
                        )
                    )
                else:
                    self.time_travel.create_checkpoint("Initial workspace baseline", verified_green=True)
            else:
                self.time_travel.create_checkpoint("Initial workspace baseline", verified_green=True)

        # Seed default Autonomous Agents Board cards if empty
        if not self.host.subagents.agent_cards:
            c1 = self.host.subagents.create_agent_card(
                name="Repo Architect",
                goal="Map Python AST symbols across `src/` and `tests/` and identify bug hotspots.",
                grid_col=0,
                grid_row=0,
            )
            c1.append_log("READY", "Awaiting deployment on `src/discounts.py` and `src/checkout.py`.")

            c2 = self.host.subagents.create_agent_card(
                name="Patch Surgeon",
                goal="Inspect failing unit tests, apply surgical diff patches, and verify exit_code=0.",
                grid_col=1,
                grid_row=0,
            )
            c2.append_log("READY", "Configured with pre-commit `ast.parse` syntax guard & 3-strike Git rollback.")

            c3 = self.host.subagents.create_agent_card(
                name="Research & Docs Scout",
                goal="Index technical specs into ChromaDB/SQLite collections and capture headless Chrome vision.",
                grid_col=2,
                grid_row=0,
            )
            c3.append_log("READY", "Connected to local vector knowledge base (384-dim L2 cosine retrieval).")

        # Seed default Mission DAG if empty
        try:
            graph = self.dag.get_dag_snapshot(self.active_mission_id)
        except Exception:
            graph = {"nodes": []}

        if not graph.get("nodes"):
            self.dag.create_mission(
                self.active_mission_id,
                goal="Diagnose, patch, and verify checkout discount microservice",
            )
            self.dag.add_node(
                self.active_mission_id,
                node_id="step-1-map",
                title="AST Repository Mapping",
                prompt="Run `ast_repo_map` on workspace to locate discount logic.",
                assigned_agent="Repo Architect",
                priority=1,
            )
            self.dag.add_node(
                self.active_mission_id,
                node_id="step-2-patch",
                title="Surgical Diff Patch on `src/discounts.py`",
                prompt="Fix `apply_coupon` in `src/discounts.py` so discount is subtracted from price.",
                assigned_agent="Patch Surgeon",
                depends_on=["step-1-map"],
                priority=2,
            )
            self.dag.add_node(
                self.active_mission_id,
                node_id="step-3-verify",
                title="Unit Test & Green Git Checkpoint",
                prompt="Run `python -m unittest discover -s tests` and snapshot green commit.",
                assigned_agent="Patch Surgeon",
                depends_on=["step-2-patch"],
                priority=3,
            )

        # Seed default Knowledge Base Collection if empty
        existing_cols = self.kb.list_collections()
        if not existing_cols:
            self.kb.create_collection(
                collection_id="feral-core-specs",
                name="Feral Architecture & Cookbook",
                description="Core engineering specifications for Qwen3.5-9B DoRA, GRPO rewards, and Phase 6 self-healing.",
            )
            docs_dir = ROOT / "outputs" / "kb_seed_docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            seed_md = docs_dir / "feral_system_architecture.md"
            seed_md.write_text(
                "# Feral Autonomous Engineering Architecture\n\n"
                "Feral runs `unsloth/Qwen3.5-9B-Base` with rank-32 DoRA adapters trained via SFT and GRPO "
                "on an NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, Blackwell sm_120). Precomputed DoRA column "
                "norms (`dora_weight_norms.safetensors`) eliminate per-token 4-bit weight dequantization, "
                "accelerating generation from 1.93 tok/s to 14.10 tok/s (7.29x speedup).\n\n"
                "## Self-Healing Reliability Stack\n\n"
                "Phase 6 equips Feral with a persistent SQLite WAL Task DAG (`dag_orchestrator.py`), "
                "Context Auto-Compactor with `AGENT_STATE.md` memory pinning (`context_compactor.py`), "
                "3-strike Git Time-Travel automatic rollback (`git_time_travel.py`), and a canonical "
                "SHA-256 tool-call Loop Watchdog (`loop_watchdog.py`).\n",
                encoding="utf-8",
            )
            self.kb.ingest_document("feral-core-specs", seed_md, chunk_chars=360)

    def broadcast_event(self, payload: Dict[str, Any]) -> None:
        """Broadcasts a JSON event to all connected WebSocket clients if an event loop is active."""
        if not self._ws_clients or self._event_loop is None:
            return
        dead: List[WebSocket] = []
        for ws in list(self._ws_clients):
            try:
                asyncio.run_coroutine_threadsafe(ws.send_json(payload), self._event_loop)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    def get_full_snapshot(self) -> Dict[str, Any]:
        """Returns the complete state for all 4 Odysseus UI hubs + Developer Workbenches."""
        base_snap = self.host.get_command_center_snapshot()
        state_md_text = (
            self.compactor.state_file.read_text(encoding="utf-8")
            if self.compactor.state_file.exists()
            else self.compactor.state.to_markdown()
        )
        return {
            "timestamp": time.time(),
            "workspace_root": str(self.workspace_root),
            # 1. The Chat Interface (Main Hub) + Right Sidebar ("Context Panel")
            "chat_hub": {
                "active_session_id": self.active_session_id,
                "sessions": self.sessions.list_sessions(limit=40),
                "is_generating": self.is_generating,
                "thinking_mode": self.active_thinking_mode,
                "messages": self.chat_ui_log[-80:],
                "context_panel": base_snap["context_panel"] or asdict(self._fallback_config),
                "available_models": base_snap["available_models"],
                "compaction": {
                    "active_tokens": self.compactor.count_messages_tokens(self.chat_messages),
                    "max_context_tokens": self.compactor.max_context_tokens,
                    "trigger_ratio": self.compactor.trigger_ratio,
                    "compaction_count": self.compactor.state.compaction_count,
                    "agent_state_markdown": state_md_text,
                },
            },
            # 2. The Autonomous Agents Board + Task DAG
            "agents_board": {
                "cards": base_snap["agents_board"],
                "dag": self.dag.get_dag_snapshot(self.active_mission_id),
            },
            # 3. Knowledge Base & Vector Storage UI (ChromaDB / SQLite Vector Store)
            "knowledge_base": {
                "collections": self.kb.list_collections(),
            },
            # 4. Integrations Panel + Hardware Cookbook
            "integrations_panel": {
                "config": asdict(self.integrations),
                "hardware_cookbook": get_hardware_cookbook_telemetry(),
            },
            # 5. Developer Workbenches (Diff Viewer, Git Time-Travel, Terminal, Vision, Watchdog)
            "workbenches": {
                "diff_ledger": base_snap["diff_ledger"],
                "git_time_travel": self.time_travel.get_timeline_snapshot(),
                "terminal_history": base_snap["terminal_history"],
                "vision_frames": base_snap["vision_frames"],
                "loop_watchdog": self.watchdog.get_status_snapshot(),
                "tool_call_log": self.host.tool_call_log[-30:],
            },
        }

    def request_stop(self) -> Dict[str, Any]:
        """Signals active GPU token generation and multi-step ReAct loops to stop immediately."""
        self._stop_requested = True
        if self.host.llm is not None:
            self.host.llm.request_abort()
        self.broadcast_event({"type": "generation_state", "is_generating": False, "stopped": True})
        return {"status": "stopping", "is_generating": self.is_generating}

    def create_new_thread(self, title: str = "New thread") -> Dict[str, Any]:
        """Persists current thread and creates + activates a clean new conversation session."""
        self._persist_active_session()
        sess = self.sessions.create_session(
            system_prompt=self._current_system_prompt(),
            workspace_root=str(self.workspace_root),
            title=title,
            activate=True,
        )
        self.active_session_id = sess["session_id"]
        self.active_thinking_mode = None
        self.chat_messages = list(sess["chat_messages"])
        self.chat_ui_log = []
        self.watchdog.history.clear()
        self.watchdog.current_temperature = self.watchdog.base_temperature
        return sess

    def switch_session(self, session_id: str) -> Dict[str, Any]:
        """Saves the current thread and activates `session_id`."""
        self._persist_active_session()
        sess = self.sessions.activate_session(session_id)
        self.active_session_id = sess["session_id"]
        self.active_thinking_mode = sess.get("thinking_mode")
        self.chat_messages = list(sess["chat_messages"]) or [
            {"role": "system", "content": self._current_system_prompt()}
        ]
        self.chat_ui_log = list(sess["chat_ui_log"])
        self.watchdog.history.clear()
        self.watchdog.current_temperature = self.watchdog.base_temperature
        return sess

    def update_session(
        self,
        session_id: str,
        *,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return self.sessions.update_session_meta(session_id, title=title, pinned=pinned)

    def delete_session(self, session_id: str) -> Dict[str, Any]:
        next_sess = self.sessions.delete_session(
            session_id=session_id,
            fallback_system_prompt=self._current_system_prompt(),
            fallback_workspace=str(self.workspace_root),
        )
        self.active_session_id = next_sess["session_id"]
        self.active_thinking_mode = next_sess.get("thinking_mode")
        self.chat_messages = list(next_sess["chat_messages"]) or [
            {"role": "system", "content": self._current_system_prompt()}
        ]
        self.chat_ui_log = list(next_sess["chat_ui_log"])
        self.watchdog.history.clear()
        self.watchdog.current_temperature = self.watchdog.base_temperature
        return next_sess

    def list_workspace_files(self, query: str = "", limit: int = 60) -> List[Dict[str, Any]]:
        """Lists text/code files in `self.workspace_root` for `@file` autocomplete and `Ctrl+K` quick jump."""
        skip_dirs = {
            ".git",
            "__pycache__",
            "node_modules",
            ".venv",
            "venv",
            ".feral_vision",
            "lora_model",
            "checkpoints",
            ".cache",
            ".huggingface",
            "outputs",
        }
        skip_exts = {
            ".safetensors",
            ".gguf",
            ".bin",
            ".pt",
            ".pth",
            ".onnx",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".webp",
            ".pdf",
            ".sqlite",
            ".sqlite-wal",
            ".sqlite-shm",
            ".exe",
            ".dll",
            ".pyc",
            ".npy",
        }
        q = query.strip().lower().lstrip("@")
        matches: List[Tuple[int, str, int]] = []
        root = self.workspace_root

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in skip_dirs]
            for fname in sorted(filenames):
                ext = Path(fname).suffix.lower()
                if ext in skip_exts:
                    continue
                full = Path(dirpath) / fname
                try:
                    sz = full.stat().st_size
                except OSError:
                    continue
                if sz > 512 * 1024:
                    continue
                rel = full.relative_to(root).as_posix()
                rel_low = rel.lower()
                fname_low = fname.lower()
                if q:
                    if fname_low.startswith(q):
                        rank = 0
                    elif rel_low.startswith(q):
                        rank = 1
                    elif q in fname_low:
                        rank = 2
                    elif q in rel_low:
                        rank = 3
                    else:
                        continue
                else:
                    rank = 0 if "/" not in rel else 1
                matches.append((rank, rel, sz))
                if not q and len(matches) >= limit * 3:
                    break

        matches.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        return [{"path": rel, "size_bytes": sz} for _, rel, sz in matches[:limit]]

    def switch_workspace(self, new_path: str) -> Dict[str, Any]:
        """Switches Feral's active repository/workspace directory cleanly at runtime."""
        target = Path(new_path).expanduser().resolve()
        if not target.exists() or not target.is_dir():
            raise ValueError(f"Directory does not exist: {target}")

        with self._inference_lock:
            self._persist_active_session()
            try:
                self.host.terminal.close()
            except Exception:
                pass
            self.workspace_root = target
            self.host.workspace_root = target
            self.host.terminal = MCPTerminalServer(workspace_root=target)
            self.host.editor = MCPCodeEditorServer(workspace_root=target)
            self.compactor = ContextCompactor(
                workspace_root=target,
                max_context_tokens=4096,
                trigger_ratio=0.75,
                keep_recent_messages=4,
                token_counter=(
                    (lambda txt: len(self.host.llm.tokenizer.encode(txt, add_special_tokens=False)))
                    if self.host.llm is not None
                    else None
                ),
            )
            self.time_travel = GitTimeTravelManager(workspace_root=target, max_strikes=3)
            sha, short = self.time_travel.get_head_sha()
            if sha:
                self.time_travel._cp_counter = 1
                self.time_travel.checkpoints.append(
                    GitCheckpoint(
                        checkpoint_id=1,
                        sha=sha,
                        short_sha=short,
                        label="Existing repository HEAD",
                        verified_green=True,
                    )
                )
            else:
                self.time_travel.create_checkpoint("Initial workspace baseline", verified_green=True)
            self._persist_active_session()
        return {"workspace_root": str(self.workspace_root), "files": self.list_workspace_files(limit=30)}

    def resolve_user_context(
        self,
        user_message: str,
        attachments: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, List[str]]:
        """
        Expands `@path/to/file.py` mentions and uploaded text attachments into line-numbered
        `<attached_context>` blocks for the LLM while keeping the visible chat bubble clean.
        """
        blocks: List[str] = []
        attached_labels: List[str] = []
        seen_paths: Set[str] = set()

        for match in re.finditer(r"(?<![A-Za-z0-9_.+-])@([A-Za-z0-9_./\\-]+)", user_message):
            raw_ref = match.group(1).strip().rstrip(".,;:!?)]}")
            if not raw_ref:
                continue
            cand = (self.workspace_root / raw_ref).resolve()
            try:
                cand.relative_to(self.workspace_root)
            except ValueError:
                continue
            if not cand.is_file():
                continue
            rel_posix = cand.relative_to(self.workspace_root).as_posix()
            if rel_posix in seen_paths:
                continue
            seen_paths.add(rel_posix)
            try:
                raw_text = cand.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            clipped = raw_text[:12000]
            numbered = "\n".join(f"{idx + 1}: {line}" for idx, line in enumerate(clipped.splitlines()))
            trunc_note = "\n... [truncated]" if len(raw_text) > 12000 else ""
            blocks.append(f'<file path="{rel_posix}">\n{numbered}{trunc_note}\n</file>')
            attached_labels.append(f"@{rel_posix}")

        for att in attachments or []:
            fname = Path(str(att.get("filename") or "snippet.txt")).name
            body = str(att.get("content") or "")
            if not body.strip():
                continue
            clipped = body[:12000]
            numbered = "\n".join(f"{idx + 1}: {line}" for idx, line in enumerate(clipped.splitlines()))
            blocks.append(f'<attachment name="{fname}">\n{numbered}\n</attachment>')
            attached_labels.append(fname)

        if not blocks:
            return user_message, []

        expanded = (
            f"{user_message}\n\n"
            "<attached_context>\n"
            + "\n\n".join(blocks)
            + "\n</attached_context>"
        )
        return expanded, attached_labels

    def execute_chat_mission(
        self,
        user_message: str,
        max_steps: int = 5,
        reset_session: bool = False,
        thinking_mode: Optional[str] = None,
        attachments: Optional[List[Dict[str, str]]] = None,
        display_user_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a user prompt or autonomous multi-step coding mission through `FeralLLMClient`,
        streaming tokens over WebSocket and enforcing `LoopWatchdog`, `ContextCompactor`,
        automatic `<tool_call>` JSON/schema self-repair, and `GitTimeTravelManager`.
        """
        if self.host.llm is None:
            raise RuntimeError("FeralLLMClient is not loaded on cuda:0 (server started with --no-llm)")

        with self._inference_lock:
            self._stop_requested = False
            self.host.llm.clear_abort()
            self.is_generating = True
            self.broadcast_event({"type": "generation_state", "is_generating": True})

            try:
                if reset_session:
                    self.chat_messages = [
                        {"role": "system", "content": self.host.llm.config_state.system_prompt}
                    ]
                    self.chat_ui_log.clear()
                    self.watchdog.history.clear()
                    self.watchdog.current_temperature = self.watchdog.base_temperature

                # Sync system prompt with Context Panel
                if self.chat_messages and self.chat_messages[0].get("role") == "system":
                    self.chat_messages[0]["content"] = self.host.llm.config_state.system_prompt

                self.active_thinking_mode = thinking_mode
                expanded_prompt, resolved_files = self.resolve_user_context(user_message, attachments=attachments)
                model_user_content = expanded_prompt
                turn_max_tokens: Optional[int] = None
                if thinking_mode == "deep":
                    model_user_content = (
                        "[DEEP THINK MODE: Reason thoroughly step-by-step inside <think>...</think>, "
                        "checking edge cases and invariants before selecting a tool or answering.]\n\n"
                        f"{expanded_prompt}"
                    )
                    turn_max_tokens = max(self.host.llm.config_state.max_new_tokens, 1024)
                elif thinking_mode == "fast":
                    model_user_content = (
                        "[FAST MODE: Keep <think> brief (1-2 sentences) and act or answer directly.]\n\n"
                        f"{expanded_prompt}"
                    )
                    turn_max_tokens = min(self.host.llm.config_state.max_new_tokens, 256)

                self.chat_messages.append({"role": "user", "content": model_user_content})
                user_entry: Dict[str, Any] = {
                    "id": len(self.chat_ui_log) + 1,
                    "role": "user",
                    "content": display_user_message or user_message,
                    "attachments": resolved_files,
                    "timestamp": time.time(),
                }
                self.chat_ui_log.append(user_entry)
                self.broadcast_event({"type": "chat_user", "entry": user_entry})

                steps_trace: List[Dict[str, Any]] = []
                final_answer = ""

                for step_idx in range(1, max_steps + 1):
                    if self._stop_requested:
                        break

                    # 1. Auto-Compact context if enabled and above threshold
                    if self.integrations.auto_compaction_enabled:
                        self.chat_messages, comp_meta = self.compactor.maybe_compact(self.chat_messages)
                        if comp_meta.get("compacted"):
                            self.broadcast_event({"type": "context_compacted", "meta": comp_meta})

                    # 2. Determine sampling temperature (escalated if LoopWatchdog triggered)
                    active_temp = (
                        max(self.host.llm.config_state.temperature, self.watchdog.current_temperature)
                        if self.integrations.loop_watchdog_enabled
                        else self.host.llm.config_state.temperature
                    )

                    # 3. Stream assistant tokens live
                    gen = self.host.llm.stream_turn(
                        self.chat_messages,
                        temperature=active_temp,
                        max_new_tokens=turn_max_tokens,
                    )
                    parsed_turn = None
                    try:
                        while True:
                            ev = next(gen)
                            if ev.get("type") == "token":
                                self.broadcast_event(
                                    {
                                        "type": "chat_stream_token",
                                        "step": step_idx,
                                        "section": ev.get("section", "answer"),
                                        "text": ev.get("text", ""),
                                    }
                                )
                            elif ev.get("type") == "complete":
                                parsed_turn = ev["parsed"]
                    except StopIteration as stop:
                        if parsed_turn is None and stop.value is not None:
                            parsed_turn = stop.value

                    if parsed_turn is None:
                        raise RuntimeError("stream_turn completed without returning a ParsedFeralTurn")

                    self.chat_messages.append({"role": "assistant", "content": parsed_turn.raw_text})

                    step_record: Dict[str, Any] = {
                        "step": step_idx,
                        "think": parsed_turn.think,
                        "tool_call": parsed_turn.tool_call,
                        "final_answer": parsed_turn.final_answer,
                        "aborted": parsed_turn.aborted,
                        "tokens_generated": parsed_turn.tokens_generated,
                        "tokens_per_sec": parsed_turn.tokens_per_sec,
                        "vram_allocated_mib": parsed_turn.vram_allocated_mib,
                        "temperature_used": active_temp,
                    }

                    # 3b. If aborted by user, persist partial turn cleanly and stop
                    if parsed_turn.aborted or self._stop_requested:
                        partial = (parsed_turn.final_answer or "").strip()
                        final_answer = f"{partial}\n\n*(Generation stopped)*".strip() if partial else "*(Generation stopped)*"
                        assistant_entry = {
                            "id": len(self.chat_ui_log) + 1,
                            "role": "assistant",
                            "think": parsed_turn.think,
                            "tool_call": None,
                            "tool_observation": None,
                            "content": final_answer,
                            "aborted": True,
                            "tokens_per_sec": parsed_turn.tokens_per_sec,
                            "vram_allocated_mib": parsed_turn.vram_allocated_mib,
                            "timestamp": time.time(),
                        }
                        self.chat_ui_log.append(assistant_entry)
                        steps_trace.append(step_record)
                        self.broadcast_event({"type": "chat_assistant", "entry": assistant_entry})
                        break

                    # 3c. Automatic 1-turn self-repair when a `<tool_call>` tag had invalid JSON or missing required args
                    if parsed_turn.attempted_tool_call and not parsed_turn.is_valid_tool_call and step_idx < max_steps:
                        repair_obs = build_tool_repair_feedback(parsed_turn)
                        step_record["tool_repair_triggered"] = parsed_turn.validation_detail
                        steps_trace.append(step_record)
                        self.chat_messages.append(
                            {"role": "user", "content": f"<tool_response>\n{repair_obs}\n</tool_response>"}
                        )
                        continue

                    # 4. If final answer (no tool call), record and finish
                    if not parsed_turn.is_valid_tool_call or parsed_turn.tool_call is None:
                        final_answer = parsed_turn.final_answer or parsed_turn.raw_text
                        assistant_entry = {
                            "id": len(self.chat_ui_log) + 1,
                            "role": "assistant",
                            "think": parsed_turn.think,
                            "tool_call": None,
                            "tool_observation": None,
                            "content": final_answer,
                            "tokens_per_sec": parsed_turn.tokens_per_sec,
                            "vram_allocated_mib": parsed_turn.vram_allocated_mib,
                            "timestamp": time.time(),
                        }
                        self.chat_ui_log.append(assistant_entry)
                        steps_trace.append(step_record)
                        self.broadcast_event({"type": "chat_assistant", "entry": assistant_entry})
                        break

                    # 5. Inspect tool call with LoopWatchdog before dispatching to MCP
                    tc_name = parsed_turn.tool_call["name"]
                    tc_args = parsed_turn.tool_call["arguments"]

                    if self.integrations.loop_watchdog_enabled:
                        verdict = self.watchdog.inspect_tool_call(tc_name, tc_args)
                    else:
                        verdict = None

                    captured_vision: Optional[Dict[str, Any]] = None
                    if verdict is not None and verdict.blocked:
                        obs = verdict.interrupt_message
                        step_record["watchdog_blocked"] = True
                        step_record["loop_type"] = verdict.loop_type
                    else:
                        frames_before = len(self.host.browser.vision_frames)
                        try:
                            obs = self.host.dispatch_tool(tc_name, tc_args)
                        except Exception as exc:
                            obs = f"ERROR: {type(exc).__name__}: {exc}\n[exit_code=1]"
                        if len(self.host.browser.vision_frames) > frames_before:
                            captured_vision = asdict(self.host.browser.vision_frames[-1])

                        # 6. If Git Time-Travel is enabled and a test or patch ran, track green/strike state
                        if self.integrations.git_time_travel_enabled and tc_name in ("apply_diff_patch", "write_file", "run_powershell"):
                            passed = obs.endswith("[exit_code=0]") and not obs.lstrip().startswith("ERROR:")
                            is_unittest = tc_name == "run_powershell" and "unittest" in str(tc_args.get("command", ""))
                            tt_res = self.time_travel.record_outcome(
                                passed=passed,
                                detail=f"{tc_name}({json.dumps(tc_args)})",
                                checkpoint_label_on_pass=(
                                    f"Verified green after {tc_name}" if (passed and is_unittest) else None
                                ),
                            )
                            if tt_res.get("rolled_back"):
                                obs = f"{obs}\n{tt_res['recovery_directive']}"

                    step_record["tool_observation"] = obs
                    steps_trace.append(step_record)

                    self.chat_messages.append(
                        {"role": "user", "content": f"<tool_response>\n{obs}\n</tool_response>"}
                    )

                    assistant_entry = {
                        "id": len(self.chat_ui_log) + 1,
                        "role": "assistant",
                        "think": parsed_turn.think,
                        "tool_call": parsed_turn.tool_call,
                        "tool_observation": obs,
                        "vision_frame": captured_vision,
                        "content": "",
                        "tokens_per_sec": parsed_turn.tokens_per_sec,
                        "vram_allocated_mib": parsed_turn.vram_allocated_mib,
                        "timestamp": time.time(),
                    }
                    self.chat_ui_log.append(assistant_entry)
                    self.broadcast_event({"type": "chat_assistant", "entry": assistant_entry})

                self.compactor.save_agent_state_md()
                self._persist_active_session()
                return {
                    "steps": steps_trace,
                    "final_answer": final_answer,
                    "total_steps": len(steps_trace),
                    "aborted": self._stop_requested,
                    "snapshot": self.get_full_snapshot(),
                }
            finally:
                self.is_generating = False
                self.broadcast_event({"type": "generation_state", "is_generating": False})

    def _rewind_to_user_turn_index(self, ui_user_pos: int) -> str:
        """Truncates `chat_ui_log` and `chat_messages` right before the `ui_user_pos`-th user bubble."""
        user_ui_indices = [idx for idx, m in enumerate(self.chat_ui_log) if m.get("role") == "user"]
        if not user_ui_indices:
            raise ValueError("No user turns in the active conversation to regenerate or edit.")
        eff_pos = max(0, min(ui_user_pos, len(user_ui_indices) - 1))
        cut_ui = user_ui_indices[eff_pos]
        original_prompt = str(self.chat_ui_log[cut_ui].get("content") or "")
        self.chat_ui_log = self.chat_ui_log[:cut_ui]

        # Find matching non-<tool_response> user messages in `self.chat_messages`
        llm_user_indices = [
            idx
            for idx, m in enumerate(self.chat_messages)
            if m.get("role") == "user" and not str(m.get("content") or "").lstrip().startswith("<tool_response>")
        ]
        if llm_user_indices:
            llm_pos = min(eff_pos, len(llm_user_indices) - 1)
            self.chat_messages = self.chat_messages[: llm_user_indices[llm_pos]]
        self.watchdog.history.clear()
        self.watchdog.current_temperature = self.watchdog.base_temperature
        self._persist_active_session()
        return original_prompt

    def regenerate_last_turn(
        self,
        max_steps: int = 5,
        thinking_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        user_count = sum(1 for m in self.chat_ui_log if m.get("role") == "user")
        if user_count == 0:
            raise ValueError("No previous prompt to regenerate.")
        last_prompt = self._rewind_to_user_turn_index(user_count - 1)
        if last_prompt.startswith("/"):
            return self.execute_slash_command(last_prompt)
        return self.execute_chat_mission(
            user_message=last_prompt,
            max_steps=max_steps,
            thinking_mode=thinking_mode if thinking_mode is not None else self.active_thinking_mode,
        )

    def edit_and_resend(
        self,
        entry_id: int,
        new_message: str,
        max_steps: int = 5,
        thinking_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        user_entries = [m for m in self.chat_ui_log if m.get("role") == "user"]
        if not user_entries:
            raise ValueError("No user message available to edit.")
        target_pos = len(user_entries) - 1
        for pos, item in enumerate(user_entries):
            if int(item.get("id", -1)) == int(entry_id):
                target_pos = pos
                break
        self._rewind_to_user_turn_index(target_pos)
        cleaned = new_message.strip()
        if cleaned.startswith("/"):
            return self.execute_slash_command(cleaned)
        return self.execute_chat_mission(
            user_message=cleaned,
            max_steps=max_steps,
            thinking_mode=thinking_mode if thinking_mode is not None else self.active_thinking_mode,
        )

    def _append_slash_exchange(
        self,
        user_text: str,
        assistant_markdown: str,
        *,
        think: str = "",
        tool_call: Optional[Dict[str, Any]] = None,
        tool_observation: Optional[str] = None,
        vision_frame: Optional[Dict[str, Any]] = None,
        tokens_per_sec: float = 0.0,
        vram_allocated_mib: float = 0.0,
        sync_llm_history: bool = True,
    ) -> Dict[str, Any]:
        """Persists both the user's slash command and Feral's rich output in `chat_ui_log`."""
        now = time.time()
        user_entry = {
            "id": len(self.chat_ui_log) + 1,
            "role": "user",
            "content": user_text,
            "timestamp": now,
        }
        self.chat_ui_log.append(user_entry)
        self.broadcast_event({"type": "chat_user", "entry": user_entry})

        assistant_entry = {
            "id": len(self.chat_ui_log) + 1,
            "role": "assistant",
            "think": think,
            "tool_call": tool_call,
            "tool_observation": tool_observation,
            "vision_frame": vision_frame,
            "content": assistant_markdown,
            "tokens_per_sec": tokens_per_sec,
            "vram_allocated_mib": vram_allocated_mib,
            "timestamp": time.time(),
        }
        self.chat_ui_log.append(assistant_entry)
        self.broadcast_event({"type": "chat_assistant", "entry": assistant_entry})

        if sync_llm_history:
            self.chat_messages.append({"role": "user", "content": user_text})
            self.chat_messages.append({"role": "assistant", "content": assistant_markdown})
        self._persist_active_session()
        return assistant_entry

    @staticmethod
    def _strip_exit_footer(text: str) -> str:
        lines = (text or "").rstrip().splitlines()
        if lines and lines[-1].strip().startswith("[exit_code="):
            lines = lines[:-1]
        return "\n".join(lines).strip()

    def execute_slash_command(
        self,
        raw_command: str,
        collection_id: str = "feral-core-specs",
    ) -> Dict[str, Any]:
        """
        Unified backend execution engine for all 13 `/` slash commands:
        `/research`, `/think`, `/fast`, `/fix`, `/map`, `/run`, `/kb`, `/agent`,
        `/compact`, `/steer`, `/model`, `/rollback`, `/clear`.
        """
        import re as _re

        m = _re.match(r"^/([a-zA-Z0-9_-]+)(?:\s+([\s\S]*))?$", raw_command.strip())
        if not m:
            raise ValueError(f"Invalid slash command syntax: {raw_command!r}")

        cmd = m.group(1).lower()
        arg = (m.group(2) or "").strip()

        # 1. /clear
        if cmd == "clear":
            self.chat_messages = [
                {
                    "role": "system",
                    "content": self.host.llm.config_state.system_prompt if self.host.llm else SYSTEM_FERAL,
                }
            ]
            self.chat_ui_log.clear()
            self.active_thinking_mode = None
            self.watchdog.history.clear()
            self.watchdog.current_temperature = self.watchdog.base_temperature
            self._persist_active_session()
            return {"status": "ok", "command": cmd, "thinking_mode": None, "snapshot": self.get_full_snapshot()}

        # 1b. /new [title] — Start a brand-new persistent thread while keeping previous threads saved
        if cmd == "new":
            sess = self.create_new_thread(title=arg or "New thread")
            return {"status": "ok", "command": cmd, "session": sess, "thinking_mode": None, "snapshot": self.get_full_snapshot()}

        # 1c. /export — Trigger instant Markdown download of the active conversation
        if cmd == "export":
            md_text = self.sessions.export_session_markdown(self.active_session_id)
            return {
                "status": "ok",
                "command": cmd,
                "export_markdown": md_text,
                "session_id": self.active_session_id,
                "snapshot": self.get_full_snapshot(),
            }

        # 1d. /workspace [path] — View or switch active local workspace directory
        if cmd == "workspace":
            if not arg:
                files = self.list_workspace_files(limit=15)
                sample = ", ".join(f"`{f['path']}`" for f in files[:8]) or "*(empty directory)*"
                entry = self._append_slash_exchange(
                    "/workspace",
                    f"**Active workspace:** `{self.workspace_root}`\n\nIndexed files: {sample}",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}
            try:
                info = self.switch_workspace(arg)
                md = f"**Switched active workspace** to `{info['workspace_root']}` (`{len(info['files'])}` code files indexed for `@file` mentions)."
            except Exception as exc:
                md = f"Could not switch workspace to `{arg}`: `{exc}`"
            entry = self._append_slash_exchange(f"/workspace {arg}", md, sync_llm_history=False)
            return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

        # 2. /compact
        if cmd == "compact":
            before_tok = self.compactor.count_messages_tokens(self.chat_messages)
            old_ratio = self.compactor.trigger_ratio
            try:
                self.compactor.trigger_ratio = 0.01
                self.chat_messages, meta = self.compactor.maybe_compact(self.chat_messages)
            finally:
                self.compactor.trigger_ratio = old_ratio
            after_tok = self.compactor.count_messages_tokens(self.chat_messages)
            self.compactor.save_agent_state_md()
            entry = self._append_slash_exchange(
                "/compact",
                f"**Context window compacted** (`{before_tok}` → `{after_tok}` tokens). Working memory pinned to `AGENT_STATE.md`.",
                sync_llm_history=False,
            )
            return {"status": "ok", "command": cmd, "entry": entry, "meta": meta, "snapshot": self.get_full_snapshot()}

        # 3. /think [prompt]
        if cmd == "think":
            if self.host.llm is not None:
                self.host.llm.update_context_panel(max_new_tokens=max(self.host.llm.config_state.max_new_tokens, 1024))
            else:
                self._fallback_config.max_new_tokens = max(self._fallback_config.max_new_tokens, 1024)

            if not arg:
                entry = self._append_slash_exchange(
                    "/think",
                    "**Deep Think mode enabled** (`1,024` max output tokens). Feral will perform extended step-by-step `<think>` analysis before acting.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "thinking_mode": "deep", "entry": entry, "snapshot": self.get_full_snapshot()}

            if self.host.llm is None:
                entry = self._append_slash_exchange(
                    f"/think {arg}",
                    "Deep Think mode set (`1,024` tokens). Start Feral without `--no-llm` to run live GPU reasoning on this prompt.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "thinking_mode": "deep", "entry": entry, "snapshot": self.get_full_snapshot()}

            res = self.execute_chat_mission(user_message=arg, max_steps=5, thinking_mode="deep")
            if self.chat_ui_log:
                for item in reversed(self.chat_ui_log):
                    if item["role"] == "user" and item["content"] == arg:
                        item["content"] = f"/think {arg}"
                        break
            res["thinking_mode"] = "deep"
            res["command"] = cmd
            res["snapshot"] = self.get_full_snapshot()
            return res

        # 4. /fast [prompt]
        if cmd == "fast":
            if self.host.llm is not None:
                self.host.llm.update_context_panel(temperature=0.0, max_new_tokens=256)
            else:
                self._fallback_config.temperature = 0.0
                self._fallback_config.max_new_tokens = 256

            if not arg:
                entry = self._append_slash_exchange(
                    "/fast",
                    "**Fast Mode enabled** (`temperature: 0.00`, `256` max output tokens) for low-latency concise replies.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "thinking_mode": "fast", "entry": entry, "snapshot": self.get_full_snapshot()}

            if self.host.llm is None:
                entry = self._append_slash_exchange(
                    f"/fast {arg}",
                    "Fast Mode set (`256` tokens). Start Feral without `--no-llm` to run live GPU generation.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "thinking_mode": "fast", "entry": entry, "snapshot": self.get_full_snapshot()}

            res = self.execute_chat_mission(user_message=arg, max_steps=4, thinking_mode="fast")
            for item in reversed(self.chat_ui_log):
                if item["role"] == "user" and item["content"] == arg:
                    item["content"] = f"/fast {arg}"
                    break
            res["thinking_mode"] = "fast"
            res["command"] = cmd
            res["snapshot"] = self.get_full_snapshot()
            return res

        # 5. /fix [target]
        if cmd == "fix":
            target_desc = arg or "the failing tests in `tests/`"
            if self.host.llm is None:
                out = self.host.dispatch_tool("run_powershell", {"command": "python -m unittest discover -s tests"})
                clean_out = self._strip_exit_footer(out)
                entry = self._append_slash_exchange(
                    f"/fix {arg or 'workspace tests'}",
                    f"Ran test diagnostic (`--no-llm` preview mode; launch `feral` with GPU enabled for autonomous patching):\n```text\n{clean_out}\n```",
                    tool_call={"name": "run_powershell", "arguments": {"command": "python -m unittest discover -s tests"}},
                    tool_observation=out,
                )
                return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

            mission = (
                f"Run `python -m unittest discover -s tests` with `run_powershell`, inspect {target_desc} "
                f"with `read_file_lines`, fix the bug using `apply_diff_patch`, and re-run the tests to verify `exit_code=0`."
            )
            res = self.execute_chat_mission(user_message=mission, max_steps=6, thinking_mode="deep")
            for item in reversed(self.chat_ui_log):
                if item["role"] == "user" and item["content"] == mission:
                    item["content"] = f"/fix {arg}".strip()
                    break
            res["command"] = cmd
            res["snapshot"] = self.get_full_snapshot()
            return res

        # 6. /map [directory]
        if cmd == "map":
            directory = arg or "."
            tc_args = {"directory": directory}
            raw_out = self.host.dispatch_tool("ast_repo_map", tc_args)
            clean_out = self._strip_exit_footer(raw_out)
            md = f"### Repository AST Symbol Map (`{directory}`)\n```python\n{clean_out}\n```"
            entry = self._append_slash_exchange(
                f"/map {directory}",
                md,
                tool_call={"name": "ast_repo_map", "arguments": tc_args},
                tool_observation=raw_out,
            )
            return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

        # 7. /run <powershell_command>
        if cmd == "run":
            if not arg:
                entry = self._append_slash_exchange(
                    "/run",
                    "Provide a PowerShell command to execute, for example: `/run Get-ChildItem src` or `/run python -m unittest discover -s tests`.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}
            tc_args = {"command": arg}
            raw_out = self.host.dispatch_tool("run_powershell", tc_args)
            clean_out = self._strip_exit_footer(raw_out)
            exit_ok = raw_out.rstrip().endswith("[exit_code=0]")
            status_tag = "exit 0" if exit_ok else "non-zero exit"
            md = f"**PowerShell (`{status_tag}`)**\n```powershell\nPS> {arg}\n{clean_out}\n```"
            entry = self._append_slash_exchange(
                f"/run {arg}",
                md,
                tool_call={"name": "run_powershell", "arguments": tc_args},
                tool_observation=raw_out,
            )
            return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

        # 8. /research <query or url> — Live Web Search + Browser Page Crawl + Chrome Screenshot + LLM Synthesis
        if cmd == "research":
            if not arg:
                entry = self._append_slash_exchange(
                    "/research",
                    "Provide a topic or URL to research, for example: `/research FastAPI WebSockets` or `/research https://fastapi.tiangolo.com`.",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

            is_url = arg.startswith(("http://", "https://"))
            tc_args = {"query": arg, "url": arg if is_url else ""}
            frames_before = len(self.host.browser.vision_frames)
            raw_web = self.host.dispatch_tool("web_research", tc_args)
            clean_web = self._strip_exit_footer(raw_web)

            vision_dict: Optional[Dict[str, Any]] = None
            if len(self.host.browser.vision_frames) > frames_before:
                vision_dict = asdict(self.host.browser.vision_frames[-1])

            think_txt = ""
            tok_s = 0.0
            vram_mib = 0.0

            if self.host.llm is not None and not clean_web.startswith("ERROR:"):
                with self._inference_lock:
                    synth_msgs = list(self.chat_messages) + [
                        {
                            "role": "user",
                            "content": (
                                f"Research query: {arg}\n\n"
                                f"Live browser & search findings:\n{clean_web[:4500]}\n\n"
                                "Write a comprehensive, well-structured Markdown research summary answering the query "
                                "directly and citing the source links `[Title](URL)` from the findings above. Do NOT emit a `<tool_call>`."
                            ),
                        }
                    ]
                    gen = self.host.llm.stream_turn(synth_msgs, max_new_tokens=512)
                    parsed_turn = None
                    try:
                        while True:
                            ev = next(gen)
                            if ev.get("type") == "token":
                                self.broadcast_event(
                                    {
                                        "type": "chat_stream_token",
                                        "step": 1,
                                        "section": ev.get("section", "answer"),
                                        "text": ev.get("text", ""),
                                    }
                                )
                            elif ev.get("type") == "complete":
                                parsed_turn = ev["parsed"]
                    except StopIteration as stop:
                        if parsed_turn is None and stop.value is not None:
                            parsed_turn = stop.value

                    if parsed_turn is not None and (parsed_turn.final_answer or parsed_turn.raw_text):
                        think_txt = parsed_turn.think
                        tok_s = parsed_turn.tokens_per_sec
                        vram_mib = parsed_turn.vram_allocated_mib
                        synthesized = (parsed_turn.final_answer or parsed_turn.raw_text).strip()
                        # Append top source links block if not already present
                        final_md = synthesized
                    else:
                        final_md = clean_web
            else:
                final_md = clean_web

            entry = self._append_slash_exchange(
                f"/research {arg}",
                final_md,
                think=think_txt,
                tool_call={"name": "web_research", "arguments": tc_args},
                tool_observation=raw_web,
                vision_frame=vision_dict,
                tokens_per_sec=tok_s,
                vram_allocated_mib=vram_mib,
            )
            return {"status": "ok", "command": cmd, "entry": entry, "vision_frame": vision_dict, "snapshot": self.get_full_snapshot()}

        # 9. /kb <question> — Semantic Vector Retrieval + Grounded Synthesis
        if cmd == "kb":
            if not arg:
                return {"status": "ok", "command": cmd, "navigate_tab": "view-kb", "snapshot": self.get_full_snapshot()}

            hits = self.kb.query_collection(collection_id=collection_id, query=arg, top_k=3)
            chunks_md = "\n\n".join(
                f"**[{i + 1}] `{h['doc_name']}`** (chunk #{h['chunk_index']}, cosine `{h['similarity']:.4f}`)\n> {h['content']}"
                for i, h in enumerate(hits)
            ) or "No matching vector chunks found."

            think_txt = ""
            tok_s = 0.0
            vram_mib = 0.0
            if self.host.llm is not None and hits:
                with self._inference_lock:
                    rag_msgs = [
                        {"role": "system", "content": self.host.llm.config_state.system_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"Question: {arg}\n\nRetrieved Knowledge Base Chunks:\n{chunks_md}\n\n"
                                "Answer the question concisely in Markdown grounded in the retrieved chunks above. Do NOT emit `<tool_call>`."
                            ),
                        },
                    ]
                    turn = self.host.llm.generate_turn(rag_msgs, max_new_tokens=320)
                    think_txt = turn.think
                    tok_s = turn.tokens_per_sec
                    vram_mib = turn.vram_allocated_mib
                    ans = (turn.final_answer or turn.raw_text).strip()
                    final_md = f"{ans}\n\n---\n### Matched Vector Chunks (`{collection_id}`)\n{chunks_md}"
            else:
                final_md = f"### Matched Vector Chunks (`{collection_id}`)\n{chunks_md}"

            entry = self._append_slash_exchange(
                f"/kb {arg}",
                final_md,
                think=think_txt,
                tokens_per_sec=tok_s,
                vram_allocated_mib=vram_mib,
            )
            return {"status": "ok", "command": cmd, "entry": entry, "results": hits, "snapshot": self.get_full_snapshot()}

        # 10. /agent <goal> — Create AND Deploy Autonomous Sub-Agent Worker
        if cmd == "agent":
            if not arg:
                return {"status": "ok", "command": cmd, "navigate_tab": "view-agents", "snapshot": self.get_full_snapshot()}

            card = self.host.subagents.create_agent_card(name="Slash Worker", goal=arg)
            if self.host.llm is not None:
                with self._inference_lock:
                    report = self.host.subagents.spawn_subagent(
                        task_prompt=arg,
                        agent_name=card.name,
                        existing_agent_id=card.agent_id,
                    )
                updated_card = self.host.subagents.agent_cards[card.agent_id]
                clean_rep = self._strip_exit_footer(report)
                md = (
                    f"### Autonomous Sub-Agent `{updated_card.agent_id}` ({updated_card.status})\n"
                    f"- **Goal:** {arg}\n"
                    f"- **Steps:** `{updated_card.steps_completed}/{updated_card.max_steps}` · "
                    f"**Context compression:** `{updated_card.child_context_tokens} → {updated_card.parent_summary_tokens}` tokens\n\n"
                    f"{clean_rep}"
                )
            else:
                md = (
                    f"Created card **`{card.agent_id}`** (*{card.name}*) on the **Agents** board with goal:\n> {arg}\n\n"
                    "*(Launch Feral with GPU weights loaded to execute sub-agent ReAct steps automatically.)*"
                )

            entry = self._append_slash_exchange(f"/agent {arg}", md)
            return {"status": "ok", "command": cmd, "card": asdict(self.host.subagents.agent_cards[card.agent_id]), "entry": entry, "snapshot": self.get_full_snapshot()}

        # 11. /steer [0.0 - 2.0]
        if cmd == "steer":
            if not arg:
                return {"status": "ok", "command": cmd, "open_context_panel": True, "snapshot": self.get_full_snapshot()}
            try:
                val = max(0.0, min(2.0, float(arg)))
            except ValueError:
                entry = self._append_slash_exchange(
                    f"/steer {arg}",
                    "Invalid scale. Provide a number between `0.00` and `2.00` (e.g. `/steer 1.25`).",
                    sync_llm_history=False,
                )
                return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

            if self.host.llm is not None:
                self.host.llm.update_context_panel(steering_scale=val)
            else:
                self._fallback_config.steering_scale = val
            entry = self._append_slash_exchange(
                f"/steer {val:.2f}",
                f"**Refusal-subspace SVD steering** set to **`{val:.2f}`** across layers `[8..14, 16..18]`.",
                sync_llm_history=False,
            )
            return {"status": "ok", "command": cmd, "steering_scale": val, "entry": entry, "snapshot": self.get_full_snapshot()}

        # 12. /model [grpo | sft | gguf | base] (or /context)
        if cmd in ("model", "context"):
            if not arg:
                return {"status": "ok", "command": cmd, "open_context_panel": True, "snapshot": self.get_full_snapshot()}
            alias_map = {
                "grpo": "Feral-Qwen3.5-9B-GRPO-DoRA",
                "sft": "Feral-Qwen3.5-9B-SFT-DoRA",
                "gguf": "Feral-Qwen3.5-9B-GGUF-Q4_K_M",
                "base": "Qwen3.5-9B-Base-ZeroShot",
            }
            chosen = alias_map.get(arg.lower(), arg)
            if self.host.llm is not None:
                self.host.llm.update_context_panel(model_id=chosen)
            else:
                self._fallback_config.model_id = chosen
            entry = self._append_slash_exchange(
                f"/{cmd} {arg}",
                f"**Active local checkpoint** switched to `{chosen}`.",
                sync_llm_history=False,
            )
            return {"status": "ok", "command": cmd, "model_id": chosen, "entry": entry, "snapshot": self.get_full_snapshot()}

        # 13. /rollback [checkpoint_id_or_sha]
        if cmd == "rollback":
            cps = self.time_travel.checkpoints
            target = arg if arg else (cps[-1].checkpoint_id if cps else 1)
            try:
                ev = self.time_travel.rollback_to_checkpoint(target, reason="slash_command_rollback")
                md = (
                    f"**Workspace restored** via Git Time-Travel to checkpoint **`#{ev['to_checkpoint_id']}`** "
                    f"(`{ev['to_short_sha']}` — *{ev['to_label']}*)."
                )
            except Exception as exc:
                md = f"Rollback could not find checkpoint `{target}` (`{exc}`)."
            entry = self._append_slash_exchange(f"/rollback {arg}".strip(), md, sync_llm_history=False)
            return {"status": "ok", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

        entry = self._append_slash_exchange(
            raw_command,
            f"Unknown command `/{cmd}`. Available commands: `/research`, `/think`, `/fast`, `/fix`, `/map`, `/run`, `/kb`, `/agent`, `/new`, `/export`, `/workspace`, `/compact`, `/steer`, `/model`, `/rollback`, `/clear`.",
            sync_llm_history=False,
        )
        return {"status": "unknown_command", "command": cmd, "entry": entry, "snapshot": self.get_full_snapshot()}

    def close(self) -> None:
        self._persist_active_session()
        self.sessions.close()
        self.host.close()


# ============================================================================
# 4. FastAPI Application Factory (`create_command_center_app`)
# ============================================================================
def create_command_center_app(center: FeralCommandCenter) -> FastAPI:
    app = FastAPI(
        title="Feral Desktop Command Center API",
        description="Odysseus-inspired local autonomous AI engineering hub powered by Qwen3.5-9B + GRPO DoRA",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    UI_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

    @app.on_event("startup")
    async def _capture_loop() -> None:
        center._event_loop = asyncio.get_running_loop()

    @app.get("/", response_class=HTMLResponse)
    async def serve_index() -> Any:
        index_file = UI_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return HTMLResponse(
            "<html><body style='background:#0b0d12;color:#e2e8f0;font-family:monospace;padding:2rem;'>"
            "<h2>Feral Command Center Backend Online</h2>"
            "<p>API Snapshot: <a style='color:#38bdf8' href='/api/snapshot'>/api/snapshot</a></p>"
            "</body></html>"
        )

    @app.get("/api/snapshot")
    async def api_snapshot() -> Dict[str, Any]:
        return center.get_full_snapshot()

    # --- Module 1: Chat Hub & Collapsible Context Panel ---
    @app.post("/api/context")
    async def api_update_context(req: ContextPanelUpdateRequest) -> Dict[str, Any]:
        if center.host.llm is not None:
            updated = center.host.llm.update_context_panel(
                model_id=req.model_id,
                system_prompt=req.system_prompt,
                temperature=req.temperature,
                top_p=req.top_p,
                max_new_tokens=req.max_new_tokens,
                steering_scale=req.steering_scale,
            )
            payload = asdict(updated)
        else:
            if req.model_id is not None:
                center._fallback_config.model_id = req.model_id
            if req.system_prompt is not None:
                center._fallback_config.system_prompt = req.system_prompt
            if req.temperature is not None:
                center._fallback_config.temperature = float(req.temperature)
            if req.top_p is not None:
                center._fallback_config.top_p = float(req.top_p)
            if req.max_new_tokens is not None:
                center._fallback_config.max_new_tokens = int(req.max_new_tokens)
            if req.steering_scale is not None:
                center._fallback_config.steering_scale = max(0.0, min(float(req.steering_scale), 2.0))
            payload = asdict(center._fallback_config)
        center.broadcast_event({"type": "context_updated", "context_panel": payload})
        return {"status": "ok", "context_panel": payload}

    @app.post("/api/chat")
    async def api_chat(req: ChatRequest) -> Dict[str, Any]:
        if center.host.llm is None:
            raise HTTPException(
                status_code=503,
                detail="Model weights are not loaded (--no-llm mode). Restart without --no-llm for GPU generation, or use /map, /run, /research, /kb, /compact, /rollback, /clear.",
            )
        loop = asyncio.get_running_loop()
        att_dicts = [a.model_dump() for a in req.attachments]
        result = await loop.run_in_executor(
            None,
            lambda: center.execute_chat_mission(
                user_message=req.message,
                max_steps=req.max_steps,
                reset_session=req.reset_session,
                thinking_mode=req.thinking_mode,
                attachments=att_dicts,
            ),
        )
        return result

    @app.post("/api/chat/stop")
    async def api_chat_stop() -> Dict[str, Any]:
        return center.request_stop()

    @app.post("/api/chat/regenerate")
    async def api_chat_regenerate(req: ChatRegenerateRequest) -> Dict[str, Any]:
        if center.host.llm is None:
            raise HTTPException(status_code=503, detail="Model weights are not loaded (--no-llm mode).")
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                None,
                lambda: center.regenerate_last_turn(
                    max_steps=req.max_steps,
                    thinking_mode=req.thinking_mode,
                ),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/chat/edit")
    async def api_chat_edit(req: ChatEditRequest) -> Dict[str, Any]:
        if center.host.llm is None and not req.message.strip().startswith("/"):
            raise HTTPException(status_code=503, detail="Model weights are not loaded (--no-llm mode).")
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                None,
                lambda: center.edit_and_resend(
                    entry_id=req.entry_id,
                    new_message=req.message,
                    max_steps=req.max_steps,
                    thinking_mode=req.thinking_mode,
                ),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    # --- Multi-Thread Session Persistence & Markdown Export ---
    @app.get("/api/sessions")
    async def api_list_sessions() -> Dict[str, Any]:
        return {
            "active_session_id": center.active_session_id,
            "sessions": center.sessions.list_sessions(limit=50),
        }

    @app.post("/api/sessions")
    async def api_create_session(req: SessionCreateRequest) -> Dict[str, Any]:
        sess = center.create_new_thread(title=req.title)
        return {"status": "ok", "session": sess, "snapshot": center.get_full_snapshot()}

    @app.post("/api/sessions/{session_id}/activate")
    async def api_activate_session(session_id: str) -> Dict[str, Any]:
        try:
            sess = center.switch_session(session_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {"status": "ok", "session": sess, "snapshot": center.get_full_snapshot()}

    @app.patch("/api/sessions/{session_id}")
    async def api_patch_session(session_id: str, req: SessionUpdateRequest) -> Dict[str, Any]:
        try:
            sess = center.update_session(session_id, title=req.title, pinned=req.pinned)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {"status": "ok", "session": sess, "snapshot": center.get_full_snapshot()}

    @app.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> Dict[str, Any]:
        next_sess = center.delete_session(session_id)
        return {"status": "ok", "active_session": next_sess, "snapshot": center.get_full_snapshot()}

    @app.get("/api/sessions/{session_id}/export")
    async def api_export_session(session_id: str, format: str = "md") -> Any:
        try:
            if format.lower() == "json":
                sess = center.sessions.get_session(session_id)
                if sess is None:
                    raise KeyError(session_id)
                return JSONResponse(sess)
            md_body = center.sessions.export_session_markdown(session_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        headers = {"Content-Disposition": f'attachment; filename="feral-{session_id}.md"'}
        return PlainTextResponse(md_body, media_type="text/markdown; charset=utf-8", headers=headers)

    # --- Workspace File Index (`@file` Mentions) & Runtime Directory Switch ---
    @app.get("/api/workspace/files")
    async def api_workspace_files(q: str = "", limit: int = 40) -> Dict[str, Any]:
        return {
            "workspace_root": str(center.workspace_root),
            "files": center.list_workspace_files(query=q, limit=max(1, min(limit, 100))),
        }

    @app.post("/api/workspace/switch")
    async def api_workspace_switch(req: WorkspaceSwitchRequest) -> Dict[str, Any]:
        try:
            info = center.switch_workspace(req.path)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"status": "ok", **info, "snapshot": center.get_full_snapshot()}

    # --- OpenAI-Compatible Local Server (`/v1/models` & `/v1/chat/completions`) ---
    @app.get("/v1/models")
    async def openai_list_models() -> Dict[str, Any]:
        now_int = int(time.time())
        models = list_available_local_models()
        return {
            "object": "list",
            "data": [
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now_int,
                    "owned_by": "feral-local",
                }
                for m in models
            ],
        }

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> Any:
        if center.host.llm is None:
            raise HTTPException(status_code=503, detail="FeralLLMClient not loaded (--no-llm mode).")
        body = await request.json()
        raw_msgs = body.get("messages") or []
        norm_msgs: List[Dict[str, str]] = []
        for m in raw_msgs:
            role = str(m.get("role") or "user")
            content = m.get("content")
            if isinstance(content, list):
                text_parts = [str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
                norm_content = "\n".join(text_parts)
            else:
                norm_content = str(content or "")
            norm_msgs.append({"role": role, "content": norm_content})

        model_name = str(body.get("model") or center.host.llm.config_state.model_id)
        temperature = body.get("temperature")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        is_stream = bool(body.get("stream", False))
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not is_stream:
            loop = asyncio.get_running_loop()

            def _run_sync() -> Any:
                with center._inference_lock:
                    center.host.llm.clear_abort()
                    return center.host.llm.generate_turn(
                        norm_msgs,
                        temperature=float(temperature) if temperature is not None else None,
                        max_new_tokens=int(max_tokens) if max_tokens is not None else None,
                    )

            turn = await loop.run_in_executor(None, _run_sync)
            prompt_toks = len(center.host.llm.tokenizer.encode(center.host.llm.format_chatml(norm_msgs), add_special_tokens=False))
            msg_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": turn.final_answer or turn.raw_text,
            }
            if turn.think:
                msg_obj["reasoning_content"] = turn.think
            return {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": turn.tokens_generated,
                    "total_tokens": prompt_toks + turn.tokens_generated,
                },
            }

        req_abort = threading.Event()
        token_queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _stream_producer() -> None:
            try:
                with center._inference_lock:
                    for ev in center.host.llm.stream_turn(
                        norm_msgs,
                        temperature=float(temperature) if temperature is not None else None,
                        max_new_tokens=int(max_tokens) if max_tokens is not None else None,
                        abort_event=req_abort,
                    ):
                        if ev.get("type") == "token":
                            asyncio.run_coroutine_threadsafe(token_queue.put(ev), loop)
            finally:
                asyncio.run_coroutine_threadsafe(token_queue.put(None), loop)

        threading.Thread(target=_stream_producer, daemon=True).start()

        async def _sse_generator() -> Any:
            try:
                first_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk)}\n\n"
                while True:
                    if await request.is_disconnected():
                        req_abort.set()
                        break
                    try:
                        ev = await asyncio.wait_for(token_queue.get(), timeout=0.4)
                    except asyncio.TimeoutError:
                        continue
                    if ev is None:
                        break
                    delta: Dict[str, str] = {}
                    if ev.get("section") == "think":
                        delta["reasoning_content"] = ev.get("text", "")
                    else:
                        delta["content"] = ev.get("text", "")
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                done_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                req_abort.set()

        return StreamingResponse(_sse_generator(), media_type="text/event-stream")

    @app.post("/api/chat/compact")
    async def api_chat_compact() -> Dict[str, Any]:
        before_tok = center.compactor.count_messages_tokens(center.chat_messages)
        old_ratio = center.compactor.trigger_ratio
        try:
            center.compactor.trigger_ratio = 0.01
            center.chat_messages, meta = center.compactor.maybe_compact(center.chat_messages)
        finally:
            center.compactor.trigger_ratio = old_ratio
        after_tok = center.compactor.count_messages_tokens(center.chat_messages)
        center.compactor.save_agent_state_md()
        return {
            "status": "compacted",
            "tokens_before": before_tok,
            "tokens_after": after_tok,
            "meta": meta,
            "snapshot": center.get_full_snapshot(),
        }

    @app.post("/api/slash/execute")
    async def api_slash_execute(req: SlashExecuteRequest) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None,
                lambda: center.execute_slash_command(
                    raw_command=req.command,
                    collection_id=req.collection_id,
                ),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return result

    @app.post("/api/slash/tool")
    async def api_slash_tool(req: SlashToolRequest) -> Dict[str, Any]:
        frames_before = len(center.host.browser.vision_frames)
        try:
            out = center.host.dispatch_tool(req.name, req.arguments)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        clean_out = center._strip_exit_footer(out)
        vision_dict = (
            asdict(center.host.browser.vision_frames[-1])
            if len(center.host.browser.vision_frames) > frames_before
            else None
        )
        formatted_content = clean_out if req.name == "web_research" else f"```text\n{clean_out}\n```"
        entry = {
            "id": len(center.chat_ui_log) + 1,
            "role": "assistant",
            "think": "",
            "tool_call": {"name": req.name, "arguments": req.arguments},
            "tool_observation": out,
            "vision_frame": vision_dict,
            "content": formatted_content,
            "tokens_per_sec": 0.0,
            "vram_allocated_mib": 0.0,
            "timestamp": time.time(),
        }
        center.chat_ui_log.append(entry)
        return {"status": "ok", "output": out, "entry": entry, "snapshot": center.get_full_snapshot()}

    @app.post("/api/chat/clear")
    async def api_chat_clear() -> Dict[str, Any]:
        center.chat_messages = [
            {
                "role": "system",
                "content": center.host.llm.config_state.system_prompt if center.host.llm else SYSTEM_FERAL,
            }
        ]
        center.chat_ui_log.clear()
        center.active_thinking_mode = None
        center.watchdog.history.clear()
        center.watchdog.current_temperature = center.watchdog.base_temperature
        center._persist_active_session()
        return {"status": "cleared", "snapshot": center.get_full_snapshot()}

    # --- Module 2: Autonomous Agents Board & Task DAG ---
    @app.post("/api/agents/create")
    async def api_create_agent(req: CreateAgentCardRequest) -> Dict[str, Any]:
        card = center.host.subagents.create_agent_card(
            name=req.name,
            goal=req.goal,
            grid_col=req.grid_col,
            grid_row=req.grid_row,
        )
        data = asdict(card)
        center.broadcast_event({"type": "agent_card_updated", "card": data})
        return {"status": "ok", "card": data}

    @app.post("/api/agents/{agent_id}/deploy")
    async def api_deploy_agent(agent_id: str) -> Dict[str, Any]:
        if agent_id not in center.host.subagents.agent_cards:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id `{agent_id}`")
        card = center.host.subagents.agent_cards[agent_id]
        loop = asyncio.get_running_loop()
        with center._inference_lock:
            report = await loop.run_in_executor(
                None,
                lambda: center.host.subagents.spawn_subagent(
                    task_prompt=card.goal,
                    agent_name=card.name,
                    existing_agent_id=agent_id,
                ),
            )
        updated_card = asdict(center.host.subagents.agent_cards[agent_id])
        center.broadcast_event({"type": "agent_card_updated", "card": updated_card})
        return {"status": "ok", "report": report, "card": updated_card}

    @app.post("/api/agents/{agent_id}/control")
    async def api_control_agent(agent_id: str, req: AgentControlRequest) -> Dict[str, Any]:
        try:
            card = center.host.subagents.set_agent_status(agent_id, req.action)
        except (KeyError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        data = asdict(card)
        center.broadcast_event({"type": "agent_card_updated", "card": data})
        return {"status": "ok", "card": data}

    @app.post("/api/agents/{agent_id}/move")
    async def api_move_agent(agent_id: str, req: AgentMoveRequest) -> Dict[str, Any]:
        try:
            card = center.host.subagents.move_agent_card(agent_id, req.grid_col, req.grid_row)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        data = asdict(card)
        center.broadcast_event({"type": "agent_card_updated", "card": data})
        return {"status": "ok", "card": data}

    @app.post("/api/dag/node")
    async def api_add_dag_node(req: CreateDAGNodeRequest) -> Dict[str, Any]:
        try:
            node = center.dag.add_node(
                mission_id=req.mission_id,
                node_id=req.node_id,
                title=req.title,
                prompt=req.prompt,
                assigned_agent=req.assigned_agent,
                depends_on=req.depends_on,
                priority=req.priority,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {
            "status": "ok",
            "node": asdict(node),
            "dag": center.dag.get_dag_snapshot(req.mission_id),
        }

    # --- Module 3: Knowledge Base & Vector Storage UI ---
    @app.post("/api/kb/collections")
    async def api_create_kb_collection(req: CreateKBCollectionRequest) -> Dict[str, Any]:
        info = center.kb.create_collection(
            collection_id=req.collection_id,
            name=req.name,
            description=req.description,
        )
        return {"status": "ok", "collection": asdict(info), "collections": center.kb.list_collections()}

    @app.post("/api/kb/upload")
    async def api_upload_kb_document(req: KBJsonUploadRequest) -> Dict[str, Any]:
        upload_dir = ROOT / "outputs" / "kb_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(req.filename).name
        target_path = upload_dir / safe_name

        if req.content_base64:
            raw_bytes = base64.b64decode(req.content_base64)
            target_path.write_bytes(raw_bytes)
        elif req.content_text is not None:
            target_path.write_text(req.content_text, encoding="utf-8")
        else:
            raise HTTPException(status_code=400, detail="Either content_text or content_base64 is required")

        progress_trace: List[float] = []

        def _on_prog(pct: float) -> None:
            progress_trace.append(pct)
            center.broadcast_event(
                {
                    "type": "kb_embedding_progress",
                    "collection_id": req.collection_id,
                    "filename": safe_name,
                    "progress_pct": pct,
                }
            )

        try:
            info = center.kb.ingest_document(
                collection_id=req.collection_id,
                file_path=target_path,
                chunk_chars=420,
                progress_callback=_on_prog,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        return {
            "status": "ok",
            "collection": asdict(info),
            "progress_trace": progress_trace,
            "collections": center.kb.list_collections(),
        }

    @app.post("/api/kb/query")
    async def api_query_kb(req: KBQueryRequest) -> Dict[str, Any]:
        hits = center.kb.query_collection(
            collection_id=req.collection_id,
            query=req.query,
            top_k=req.top_k,
        )
        return {"status": "ok", "results": hits}

    # --- Module 4: Integrations Panel & Developer Workbenches ---
    @app.post("/api/integrations")
    async def api_update_integrations(req: IntegrationsUpdateRequest) -> Dict[str, Any]:
        updates = req.model_dump(exclude_none=True)
        for k, v in updates.items():
            if hasattr(center.integrations, k):
                setattr(center.integrations, k, v)

        # Mirror browser settings into MCPBrowserVisionServer
        center.host.browser.update_integrations(
            searxng_enabled=center.integrations.searxng_enabled,
            searxng_endpoint=center.integrations.searxng_endpoint,
            headless_browser_enabled=center.integrations.headless_browser_enabled,
            vision_screenshots_enabled=center.integrations.vision_screenshots_enabled,
        )
        return {
            "status": "ok",
            "integrations": asdict(center.integrations),
            "hardware_cookbook": get_hardware_cookbook_telemetry(),
        }

    @app.post("/api/workbenches/terminal")
    async def api_run_terminal(req: TerminalCommandRequest) -> Dict[str, Any]:
        out = center.host.dispatch_tool("run_powershell", {"command": req.command})
        return {
            "status": "ok",
            "output": out,
            "terminal_history": [asdict(r) for r in center.host.terminal.session.history[-20:]],
        }

    @app.post("/api/workbenches/vision")
    async def api_capture_vision(req: VisionCaptureRequest) -> Dict[str, Any]:
        out = center.host.dispatch_tool("web_research", {"query": req.query, "url": req.url})
        return {
            "status": "ok",
            "output": out,
            "vision_frames": [asdict(f) for f in center.host.browser.vision_frames[-5:]],
        }

    @app.post("/api/workbenches/rollback-patch")
    async def api_rollback_patch(req: RollbackPatchRequest) -> Dict[str, Any]:
        out = center.host.editor.rollback_patch(req.patch_id)
        return {
            "status": "ok",
            "output": out,
            "diff_ledger": [asdict(d) for d in center.host.editor.diff_history],
        }

    @app.post("/api/workbenches/rollback-git")
    async def api_rollback_git(req: RollbackGitRequest) -> Dict[str, Any]:
        try:
            event = center.time_travel.rollback_to_checkpoint(
                req.checkpoint_id_or_sha,
                reason="ui_manual_time_travel",
            )
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {
            "status": "ok",
            "event": event,
            "git_time_travel": center.time_travel.get_timeline_snapshot(),
        }

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        center._ws_clients.add(ws)
        try:
            await ws.send_json({"type": "snapshot", "snapshot": center.get_full_snapshot()})
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type", "")
                if mtype == "ping":
                    await ws.send_json({"type": "pong", "timestamp": time.time()})
                elif mtype == "chat":
                    prompt = str(msg.get("message", "")).strip()
                    if prompt:
                        loop = asyncio.get_running_loop()
                        res = await loop.run_in_executor(
                            None,
                            lambda: center.execute_chat_mission(
                                user_message=prompt,
                                max_steps=int(msg.get("max_steps", 4)),
                            ),
                        )
                        await ws.send_json({"type": "chat_complete", "result": res})
        except WebSocketDisconnect:
            pass
        finally:
            center._ws_clients.discard(ws)

    return app


# ============================================================================
# 5. Automated End-to-End API + WebSocket Verification Suite
# ============================================================================
def run_self_test() -> None:
    from fastapi.testclient import TestClient

    print("1. Initializing `FeralCommandCenter` on RTX 5070 Ti (`cuda:0`)...")
    if SANDBOX_WORKSPACE.exists():
        import os, stat
        shutil.rmtree(SANDBOX_WORKSPACE, onexc=lambda fn, p, _: (os.chmod(p, stat.S_IWRITE), fn(p)))
    for db_file in (DAG_DB_PATH, KB_DB_PATH):
        for ext in ("", "-wal", "-shm"):
            p = Path(str(db_file) + ext)
            if p.exists():
                p.unlink()

    center = FeralCommandCenter(workspace_root=SANDBOX_WORKSPACE, load_llm=True)
    app = create_command_center_app(center)

    try:
        with TestClient(app) as client:
            print("\n2. Testing `GET /api/snapshot` & RTX 5070 Ti Hardware Cookbook Telemetry...")
            r_snap = client.get("/api/snapshot")
            assert r_snap.status_code == 200
            snap = r_snap.json()
            hw = snap["integrations_panel"]["hardware_cookbook"]
            print(
                f"   - GPU Detected        : {hw['device_name']} ({hw['architecture']}, {hw['compute_capability']})"
            )
            print(
                f"   - VRAM Telemetry      : {hw['vram_allocated_mib']} MiB allocated / {hw['total_vram_mib']} MiB total ({hw['vram_utilization_pct']}%)"
            )
            print(f"   - Cookbook Recipe     : {hw['cookbook_recommendations']['active_precision_recipe']}")
            assert "RTX 5070 Ti" in hw["device_name"]
            assert hw["vram_allocated_mib"] > 4000.0
            assert len(snap["agents_board"]["cards"]) == 3
            assert len(snap["knowledge_base"]["collections"]) >= 1

            print("\n3. Testing Module 1 (Context Panel Update & Live WebSocket + Chat ReAct Loop)...")
            r_ctx = client.post(
                "/api/context",
                json={"temperature": 0.0, "max_new_tokens": 160},
            )
            assert r_ctx.status_code == 200
            assert r_ctx.json()["context_panel"]["max_new_tokens"] == 160

            with client.websocket_connect("/ws") as ws:
                init_msg = ws.receive_json()
                assert init_msg["type"] == "snapshot"
                ws.send_json({"type": "ping"})
                pong = ws.receive_json()
                assert pong["type"] == "pong"

            r_chat = client.post(
                "/api/chat",
                json={
                    "message": "Read lines 1 to 5 of `src/discounts.py` using `read_file_lines` and tell me what bug is on line 3.",
                    "max_steps": 3,
                },
            )
            assert r_chat.status_code == 200
            chat_res = r_chat.json()
            steps = chat_res["steps"]
            assert len(steps) >= 1
            print(
                f"   - Chat ReAct Steps    : {len(steps)} step(s) | Step 1 speed={steps[0]['tokens_per_sec']} tok/s | VRAM={steps[0]['vram_allocated_mib']} MiB"
            )
            print(f"   - Final Answer Excerpt: {chat_res['final_answer'][:110]!r}")

            print("\n4. Testing Module 2 (Autonomous Agents Board: Create, Move, Pause/Resume & Deploy)...")
            r_ag = client.post(
                "/api/agents/create",
                json={
                    "name": "Unit Test Auditor",
                    "goal": "Read `src/discounts.py` (lines 1-5) with `read_file_lines` and report the formula.",
                    "grid_col": 1,
                    "grid_row": 1,
                },
            )
            assert r_ag.status_code == 200
            agent_id = r_ag.json()["card"]["agent_id"]

            r_mv = client.post(f"/api/agents/{agent_id}/move", json={"grid_col": 2, "grid_row": 1})
            assert r_mv.status_code == 200
            assert r_mv.json()["card"]["grid_col"] == 2

            r_pause = client.post(f"/api/agents/{agent_id}/control", json={"action": "pause"})
            assert r_pause.json()["card"]["status"] == "Paused"
            r_resume = client.post(f"/api/agents/{agent_id}/control", json={"action": "resume"})
            assert r_resume.status_code == 200

            r_dep = client.post(f"/api/agents/{agent_id}/deploy")
            assert r_dep.status_code == 200
            dep_card = r_dep.json()["card"]
            print(
                f"   - Deployed Card `{agent_id}` : status={dep_card['status']}, steps={dep_card['steps_completed']}, console_lines={len(dep_card['console_log'])}"
            )
            assert dep_card["status"] == "Completed"
            assert len(dep_card["console_log"]) >= 4

            print("\n5. Testing Module 3 (Knowledge Base & Vector Storage UI: `.pdf` Upload + Cosine Query)...")
            pdf_tmp = ROOT / "outputs" / "kb_uploads" / "odysseus_ui_spec.pdf"
            pdf_tmp.parent.mkdir(parents=True, exist_ok=True)
            build_minimal_pdf(
                pdf_tmp,
                [
                    "Odysseus Desktop Command Center Specification",
                    "Module 1 provides the Main Chat Hub and Collapsible Context Panel.",
                    "Module 2 provides the Autonomous Agents Board with rolling console logs.",
                    "Module 3 provides ChromaDB SQLite vector collections with progress bars.",
                    "Module 4 provides the Integrations Panel for SearXNG, IMAP SMTP, and Calendar.",
                ],
            )
            pdf_b64 = base64.b64encode(pdf_tmp.read_bytes()).decode("ascii")
            r_up = client.post(
                "/api/kb/upload",
                json={
                    "collection_id": "feral-core-specs",
                    "filename": "odysseus_ui_spec.pdf",
                    "content_base64": pdf_b64,
                },
            )
            assert r_up.status_code == 200
            up_data = r_up.json()
            print(
                f"   - PDF Ingested        : progress_trace={up_data['progress_trace']}% | total_docs={up_data['collection']['document_count']}"
            )
            assert up_data["collection"]["embedding_progress_pct"] == 100.0

            r_q = client.post(
                "/api/kb/query",
                json={
                    "collection_id": "feral-core-specs",
                    "query": "Which module provides the Integrations Panel for SearXNG and IMAP SMTP?",
                    "top_k": 2,
                },
            )
            assert r_q.status_code == 200
            top_hit = r_q.json()["results"][0]
            print(
                f"   - Vector Query Top-1  : doc=`{top_hit['doc_name']}` (similarity={top_hit['similarity']})"
            )
            assert top_hit["doc_name"] == "odysseus_ui_spec.pdf"

            print("\n6. Testing Module 4 (Integrations Panel Toggles: SearXNG, IMAP/SMTP, Calendar)...")
            r_int = client.post(
                "/api/integrations",
                json={
                    "searxng_enabled": True,
                    "searxng_endpoint": "http://127.0.0.1:8080/search",
                    "email_enabled": True,
                    "imap_port": 1143,
                    "calendar_sync_enabled": True,
                },
            )
            assert r_int.status_code == 200
            int_cfg = r_int.json()["integrations"]
            print(
                f"   - Integrations Saved  : searxng={int_cfg['searxng_enabled']}, email={int_cfg['email_enabled']}, calendar={int_cfg['calendar_sync_enabled']}"
            )
            assert int_cfg["searxng_enabled"] is True
            assert int_cfg["email_enabled"] is True
            assert int_cfg["calendar_sync_enabled"] is True

        print(
            "\nPHASE 7 STEP 1 (`server_command_center.py`): PASS -> FastAPI + WebSocket orchestrator verified on RTX 5070 Ti!"
        )
    finally:
        center.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feral Desktop Command Center Server")
    parser.add_argument("--serve", action="store_true", help="Run the live Uvicorn HTTP/WebSocket server")
    parser.add_argument("--no-llm", action="store_true", help="Boot UI/API server without loading 9B GPU weights")
    parser.add_argument("--open", action="store_true", help="Open http://host:port in the default browser once ready")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--workspace", default="", help="Target workspace directory (defaults to command_center_workspace)")
    args = parser.parse_args()

    if args.serve:
        ws_root = Path(args.workspace).expanduser().resolve() if args.workspace else SANDBOX_WORKSPACE
        print(f"Starting Feral Studio on http://{args.host}:{args.port} (workspace={ws_root}, loading model={not args.no_llm})...", flush=True)
        cc = FeralCommandCenter(workspace_root=ws_root, load_llm=not args.no_llm)
        fastapi_app = create_command_center_app(cc)
        if args.open:
            import webbrowser
            threading.Timer(1.2, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
        print(f"Feral Studio ready -> http://{args.host}:{args.port}", flush=True)
        uvicorn.run(fastapi_app, host=args.host, port=args.port)
    else:
        run_self_test()
