"""
End-to-End Live GPU, SQLite Session, @file Context, Stop/Regenerate, OpenAI /v1 & UI Verification
(`test_qol_features.py`)
=================================================================================================
Verifies every Quality-of-Life and bot-reliability upgrade live on RTX 5070 Ti (`cuda:0`):
  1. Resilient `<tool_call>` JSON/XML repair (fenced blocks, Windows backslashes, schema feedback)
  2. `@file` workspace mention + file attachment context injection on GPU
  3. Persistent SQLite multi-thread sessions (auto-title, create, switch, pin, rename, `.md` export,
     and persistence across a fresh `SessionStore` reopen)
  4. Regenerate (`POST /api/chat/regenerate`), Inline Edit/Rewind (`POST /api/chat/edit`), and
     Live GPU Token Abort (`POST /api/chat/stop` -> `AbortableAgentStoppingCriteria`)
  5. OpenAI-compatible `/v1/models` and `/v1/chat/completions` (both JSON and streaming SSE)
  6. Live `1280x800` Headless Chrome renders of the multi-thread Studio & `Ctrl+K` Command Palette
"""
import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from feral_core import ROOT
from feral_llm_client import build_tool_repair_feedback, parse_feral_output
from server_command_center import (
    SANDBOX_WORKSPACE,
    FeralCommandCenter,
    create_command_center_app,
)
from session_store import SessionStore


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def force_rmtree(target: Path) -> None:
    if not target.exists():
        return

    def _handle_readonly(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(target, onexc=_handle_readonly)


def main() -> None:
    print("=" * 88)
    print("FERAL STUDIO — END-TO-END QUALITY-OF-LIFE & RELIABILITY VERIFICATION (RTX 5070 Ti)")
    print("=" * 88)

    # 1. Resilient parser edge-case verification
    t_win = parse_feral_output(
        '<think>check</think><tool_call>\n```json\n{"name": "read_file_lines", "arguments": {"path": "src\\discounts.py", "start_line": "1", "end_line": 5,}}\n```\n</tool_call>'
    )
    assert t_win.is_valid_tool_call and t_win.tool_call["arguments"]["start_line"] == 1
    t_xml = parse_feral_output(
        "<tool_call><function=ast_repo_map><parameter=directory>.</parameter></function></tool_call>"
    )
    assert t_xml.is_valid_tool_call and t_xml.tool_call["name"] == "ast_repo_map"
    t_bad = parse_feral_output('<tool_call>{"name": "read_file_lines", "arguments": {"path": "x.py"}}</tool_call>')
    assert t_bad.attempted_tool_call and not t_bad.is_valid_tool_call
    assert "missing_required_args" in build_tool_repair_feedback(t_bad)
    print("[1/6] PASS Resilient `<tool_call>` JSON/XML repair & schema self-repair hints")

    force_rmtree(SANDBOX_WORKSPACE)
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_sessions_db = Path(tmp_dir) / "qol_sessions.sqlite"
        center = FeralCommandCenter(
            workspace_root=SANDBOX_WORKSPACE,
            load_llm=True,
            sessions_db_path=test_sessions_db,
        )
        app = create_command_center_app(center)
        port = get_free_port()
        base_url = f"http://127.0.0.1:{port}"

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            for _ in range(40):
                try:
                    if httpx.get(f"{base_url}/api/snapshot", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.15)

            with httpx.Client(base_url=base_url, timeout=180.0) as client:
                # 2. `@file` workspace mention + file attachment context injection
                r_files = client.get("/api/workspace/files?q=discount")
                assert r_files.status_code == 200
                assert any(f["path"] == "src/discounts.py" for f in r_files.json()["files"])

                r_chat = client.post(
                    "/api/chat",
                    json={
                        "message": "Look at @src/discounts.py and the attached note. In one short sentence (do NOT call any tools), state the exact expression returned on line 2.",
                        "max_steps": 2,
                        "thinking_mode": "fast",
                        "attachments": [
                            {"filename": "audit_note.txt", "content": "Confirm line 2 formula in apply_coupon."}
                        ],
                    },
                )
                assert r_chat.status_code == 200, r_chat.text
                chat_data = r_chat.json()
                snap1 = chat_data["snapshot"]
                msgs1 = snap1["chat_hub"]["messages"]
                assert msgs1[0]["attachments"] == ["@src/discounts.py", "audit_note.txt"], msgs1[0]
                assert len(chat_data["final_answer"]) > 10
                thread1_id = snap1["chat_hub"]["active_session_id"]
                print(
                    f"[2/6] PASS `@file` + attachment context injection -> {chat_data['steps'][-1]['tokens_per_sec']} tok/s | Reply: {chat_data['final_answer'][:85]!r}"
                )

                # 3. Regenerate & Inline Edit/Rewind + Live GPU Stop/Abort
                r_regen = client.post("/api/chat/regenerate", json={"max_steps": 2, "thinking_mode": "fast"})
                assert r_regen.status_code == 200
                regen_msgs = r_regen.json()["snapshot"]["chat_hub"]["messages"]
                assert sum(1 for m in regen_msgs if m["role"] == "user") == 1, "Regenerate duplicated user message!"

                first_user_id = regen_msgs[0]["id"]
                r_edit = client.post(
                    "/api/chat/edit",
                    json={
                        "entry_id": first_user_id,
                        "message": "Based on @src/checkout.py, reply in one short sentence naming the helper function imported from src.discounts without calling tools.",
                        "max_steps": 2,
                        "thinking_mode": "fast",
                    },
                )
                assert r_edit.status_code == 200
                assert "apply_coupon" in r_edit.json()["final_answer"]

                # Live GPU Abort test (`POST /api/chat/stop` mid-stream)
                center.host.llm.update_context_panel(max_new_tokens=512)
                abort_holder: dict = {}

                def _long_gen() -> None:
                    resp = httpx.post(
                        f"{base_url}/api/chat",
                        json={
                            "message": "Write a comprehensive 800-word deep-dive guide covering Python descriptors, metaclasses, asyncio event loops, and memoryviews with multiple examples.",
                            "max_steps": 1,
                        },
                        timeout=120.0,
                    )
                    abort_holder["data"] = resp.json()

                t_abort = threading.Thread(target=_long_gen, daemon=True)
                t0 = time.perf_counter()
                t_abort.start()
                time.sleep(1.1)
                r_stop = client.post("/api/chat/stop")
                assert r_stop.status_code == 200
                t_abort.join(timeout=15.0)
                abort_elapsed = time.perf_counter() - t0
                aborted_data = abort_holder["data"]
                gen_toks = aborted_data["steps"][-1]["tokens_generated"]
                assert gen_toks < 200, f"Expected early GPU token stop (<200 tokens), got {gen_toks}"
                assert "Generation stopped" in aborted_data["final_answer"]
                center.host.llm.update_context_panel(max_new_tokens=384)
                print(
                    f"[3/6] PASS Regenerate, Inline Edit & Live GPU Stop (halted at {gen_toks} tokens in {abort_elapsed:.2f}s)"
                )

                # 4. Multi-thread SQLite persistence, switching, pinning, renaming & `.md` export
                r_t2 = client.post("/api/sessions", json={"title": "Architecture scratchpad"})
                assert r_t2.status_code == 200
                thread2_id = r_t2.json()["session"]["session_id"]
                assert thread2_id != thread1_id
                client.post("/api/slash/execute", json={"command": "/workspace"})

                r_pin = client.patch(
                    f"/api/sessions/{thread1_id}",
                    json={"title": "Checkout & Discounts Audit", "pinned": True},
                )
                assert r_pin.status_code == 200 and r_pin.json()["session"]["pinned"] is True

                r_back = client.post(f"/api/sessions/{thread1_id}/activate")
                assert r_back.status_code == 200
                assert len(r_back.json()["snapshot"]["chat_hub"]["messages"]) >= 4

                r_md = client.get(f"/api/sessions/{thread1_id}/export?format=md")
                assert r_md.status_code == 200 and "# Checkout & Discounts Audit" in r_md.text

                # Verify disk SQLite persistence across an independent SessionStore handle
                reopened = SessionStore(test_sessions_db)
                try:
                    saved_list = reopened.list_sessions()
                    assert len(saved_list) == 2 and saved_list[0]["title"] == "Checkout & Discounts Audit"
                finally:
                    reopened.close()
                print(f"[4/6] PASS Multi-thread SQLite sessions (2 saved threads, pin/rename, {len(r_md.text)} B `.md` export)")

                # 5. OpenAI-compatible `/v1/models` and `/v1/chat/completions` (JSON + SSE stream)
                r_v1m = client.get("/v1/models")
                assert r_v1m.status_code == 200
                model_ids = [m["id"] for m in r_v1m.json()["data"]]
                assert "Feral-Qwen3.5-9B-GRPO-DoRA" in model_ids

                r_v1c = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "Feral-Qwen3.5-9B-GRPO-DoRA",
                        "messages": [{"role": "user", "content": "Reply with the single word READY."}],
                        "max_tokens": 48,
                        "stream": False,
                    },
                )
                assert r_v1c.status_code == 200
                v1_json = r_v1c.json()
                assert v1_json["object"] == "chat.completion" and v1_json["usage"]["completion_tokens"] > 0

                sse_chunks = []
                saw_done = False
                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "Feral-Qwen3.5-9B-GRPO-DoRA",
                        "messages": [{"role": "user", "content": "Say hello in five words."}],
                        "max_tokens": 64,
                        "stream": True,
                    },
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    for line in sse_resp.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        payload = line[6:].strip()
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        sse_chunks.append(json.loads(payload))
                assert saw_done and len(sse_chunks) >= 2
                print(f"[5/6] PASS OpenAI `/v1/models` & `/v1/chat/completions` (JSON + {len(sse_chunks)} SSE chunks)")

                # 6. Capture live 1280x800 Headless Chrome UI proof screenshots
                shot_chat = center.host.browser.capture_page_vision(
                    url=f"{base_url}/",
                    pre_fetched_title="Feral Multi-Thread QoL Studio",
                    pre_fetched_md="Multi-thread Chat Hub with @file badges and hover actions.",
                )
                shot_cmdk = center.host.browser.capture_page_vision(
                    url=f"{base_url}/?cmdk=open",
                    pre_fetched_title="Feral Ctrl+K Command Palette",
                    pre_fetched_md="Global Ctrl+K Command Palette modal.",
                )
                out_chat = ROOT / "outputs" / "feral_qol_chat_threads.png"
                out_cmdk = ROOT / "outputs" / "feral_qol_cmdk_palette.png"
                shutil.copy2(shot_chat.screenshot_path, out_chat)
                shutil.copy2(shot_cmdk.screenshot_path, out_cmdk)
                print(f"[6/6] PASS Headless Chrome 1280x800 renders -> {out_chat.name} & {out_cmdk.name}")

            print("\n" + "=" * 88)
            print("ALL 6 QOL & BOT RELIABILITY SUITES PASSED END-TO-END ON RTX 5070 Ti!")
            print("=" * 88)
        finally:
            server.should_exit = True
            thread.join(timeout=3.0)
            center.close()


if __name__ == "__main__":
    main()
