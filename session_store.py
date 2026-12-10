"""
Persistent Multi-Thread Chat Session Store (`session_store.py`)
===============================================================
SQLite-backed conversation persistence for Feral Studio (`outputs/command_center_sessions.sqlite`).

Features:
  - Multi-thread session management (create, switch, auto-title, rename, pin, delete)
  - Crash-safe WAL persistence of both LLM `chat_messages` and rich UI `chat_ui_log` cards
  - Remembers the active thread across server restarts via `app_meta`
  - One-click Markdown (`.md`) and JSON conversation transcript export
"""
import json
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from feral_core import ROOT

DEFAULT_SESSIONS_DB = ROOT / "outputs" / "command_center_sessions.sqlite"


def derive_session_title(raw_user_text: str) -> str:
    """Generates a concise, readable sidebar title from the first user prompt or slash command."""
    text = (raw_user_text or "").strip()
    text = re.sub(r"<attached_context>[\s\S]*?</attached_context>", "", text).strip()
    if not text:
        return "New thread"

    first_line = text.splitlines()[0].strip()
    slash_match = re.match(r"^/([a-zA-Z0-9_-]+)(?:\s+(.*))?$", first_line)
    if slash_match:
        cmd = slash_match.group(1).lower()
        rest = (slash_match.group(2) or "").strip()
        prefix_map = {
            "research": "Research",
            "fix": "Fix",
            "agent": "Agent",
            "kb": "KB",
            "map": "Repo map",
            "run": "PS",
            "think": "Deep think",
            "fast": "Quick",
        }
        label = prefix_map.get(cmd, f"/{cmd}")
        first_line = f"{label}: {rest}" if rest else label

    first_line = re.sub(r"[`*_#]+", "", first_line)
    first_line = re.sub(r"\s+", " ", first_line).strip()
    if len(first_line) <= 46:
        return first_line or "New thread"
    clipped = first_line[:45].rsplit(" ", 1)[0]
    return f"{clipped or first_line[:45]}…"


class SessionStore:
    """Thread-safe SQLite session store for multi-thread chat persistence and export."""

    def __init__(self, db_path: Path = DEFAULT_SESSIONS_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                custom_title INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                thinking_mode TEXT,
                workspace_root TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                ui_log_json TEXT NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0,
                preview_text TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_order
                ON chat_sessions(pinned DESC, updated_at DESC);

            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _get_meta(self, key: str) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO app_meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self._conn.commit()

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "custom_title": bool(row["custom_title"]),
            "pinned": bool(row["pinned"]),
            "thinking_mode": row["thinking_mode"],
            "workspace_root": row["workspace_root"],
            "message_count": int(row["message_count"]),
            "preview_text": row["preview_text"],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    @classmethod
    def _row_to_full(cls, row: sqlite3.Row) -> Dict[str, Any]:
        summary = cls._row_to_summary(row)
        summary["chat_messages"] = json.loads(row["messages_json"])
        summary["chat_ui_log"] = json.loads(row["ui_log_json"])
        return summary

    @staticmethod
    def _compact_old_vision_frames(ui_log: List[Dict[str, Any]], keep_latest_pngs: int = 3) -> List[Dict[str, Any]]:
        """Preserves full PNG screenshots on the newest vision cards while trimming ancient base64 blobs."""
        vision_indices = [
            idx for idx, item in enumerate(ui_log) if isinstance(item.get("vision_frame"), dict) and item["vision_frame"].get("base64_png")
        ]
        if len(vision_indices) <= keep_latest_pngs:
            return ui_log
        drop_set = set(vision_indices[:-keep_latest_pngs])
        trimmed: List[Dict[str, Any]] = []
        for idx, item in enumerate(ui_log):
            if idx in drop_set:
                copy_item = dict(item)
                vf = dict(copy_item["vision_frame"])
                vf["base64_png"] = ""
                copy_item["vision_frame"] = vf
                trimmed.append(copy_item)
            else:
                trimmed.append(item)
        return trimmed

    def create_session(
        self,
        system_prompt: str,
        workspace_root: str,
        title: str = "New thread",
        activate: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            session_id = f"sess-{uuid.uuid4().hex[:8]}"
            init_messages = [{"role": "system", "content": system_prompt}]
            self._conn.execute(
                """
                INSERT INTO chat_sessions(
                    session_id, title, custom_title, pinned, thinking_mode,
                    workspace_root, messages_json, ui_log_json, message_count,
                    preview_text, created_at, updated_at
                ) VALUES (?, ?, ?, 0, NULL, ?, ?, '[]', 0, '', ?, ?)
                """,
                (
                    session_id,
                    title.strip() or "New thread",
                    1 if (title.strip() and title.strip() != "New thread") else 0,
                    str(workspace_root),
                    json.dumps(init_messages, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            if activate:
                self._set_meta("active_session_id", session_id)
            return self.get_session(session_id)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_full(row) if row else None

    def list_sessions(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, title, custom_title, pinned, thinking_mode,
                       workspace_root, message_count, preview_text, created_at, updated_at
                FROM chat_sessions
                ORDER BY pinned DESC, updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [self._row_to_summary(r) for r in rows]

    def get_or_create_active_session(self, system_prompt: str, workspace_root: str) -> Dict[str, Any]:
        with self._lock:
            active_id = self._get_meta("active_session_id")
            if active_id:
                existing = self.get_session(active_id)
                if existing is not None:
                    return existing
            rows = self.list_sessions(limit=1)
            if rows:
                first_id = rows[0]["session_id"]
                self._set_meta("active_session_id", first_id)
                return self.get_session(first_id)  # type: ignore[return-value]
            return self.create_session(system_prompt=system_prompt, workspace_root=workspace_root, activate=True)

    def activate_session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self.get_session(session_id)
            if sess is None:
                raise KeyError(f"Unknown session_id `{session_id}`")
            self._set_meta("active_session_id", session_id)
            return sess

    def save_session_state(
        self,
        session_id: str,
        chat_messages: List[Dict[str, Any]],
        chat_ui_log: List[Dict[str, Any]],
        thinking_mode: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT title, custom_title, workspace_root FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown session_id `{session_id}`")

            title = str(row["title"])
            custom_title = int(row["custom_title"])
            eff_workspace = str(workspace_root) if workspace_root is not None else str(row["workspace_root"])

            first_user = next((m for m in chat_ui_log if m.get("role") == "user" and m.get("content")), None)
            if not custom_title and first_user:
                title = derive_session_title(str(first_user["content"]))
            elif not custom_title and not chat_ui_log:
                title = "New thread"

            preview = ""
            for item in reversed(chat_ui_log):
                txt = str(item.get("content") or "").strip()
                if txt:
                    preview = re.sub(r"\s+", " ", txt)[:90]
                    break

            safe_ui_log = self._compact_old_vision_frames(chat_ui_log, keep_latest_pngs=3)
            now = time.time()
            self._conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?,
                    thinking_mode = ?,
                    workspace_root = ?,
                    messages_json = ?,
                    ui_log_json = ?,
                    message_count = ?,
                    preview_text = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    title,
                    thinking_mode,
                    eff_workspace,
                    json.dumps(chat_messages, ensure_ascii=False),
                    json.dumps(safe_ui_log, ensure_ascii=False),
                    len(safe_ui_log),
                    preview,
                    now,
                    session_id,
                ),
            )
            self._conn.commit()
            return self.get_session(session_id)  # type: ignore[return-value]

    def update_session_meta(
        self,
        session_id: str,
        *,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            sess = self.get_session(session_id)
            if sess is None:
                raise KeyError(f"Unknown session_id `{session_id}`")
            new_title = title.strip() if (title is not None and title.strip()) else sess["title"]
            new_custom = 1 if (title is not None and title.strip()) else (1 if sess["custom_title"] else 0)
            new_pinned = (1 if pinned else 0) if pinned is not None else (1 if sess["pinned"] else 0)
            self._conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, custom_title = ?, pinned = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (new_title, new_custom, new_pinned, time.time(), session_id),
            )
            self._conn.commit()
            return self.get_session(session_id)  # type: ignore[return-value]

    def delete_session(
        self,
        session_id: str,
        fallback_system_prompt: str,
        fallback_workspace: str,
    ) -> Dict[str, Any]:
        """Deletes `session_id` and returns the next active session (creating a fresh one if empty)."""
        with self._lock:
            self._conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()

            active_id = self._get_meta("active_session_id")
            remaining = self.list_sessions(limit=5)
            if active_id and active_id != session_id:
                keep = self.get_session(active_id)
                if keep is not None:
                    return keep
            if remaining:
                next_id = remaining[0]["session_id"]
                self._set_meta("active_session_id", next_id)
                return self.get_session(next_id)  # type: ignore[return-value]
            return self.create_session(
                system_prompt=fallback_system_prompt,
                workspace_root=fallback_workspace,
                activate=True,
            )

    def export_session_markdown(self, session_id: str) -> str:
        """Exports a full conversation thread as clean, readable GitHub-Flavored Markdown."""
        with self._lock:
            sess = self.get_session(session_id)
            if sess is None:
                raise KeyError(f"Unknown session_id `{session_id}`")

            dt_str = datetime.fromtimestamp(sess["updated_at"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            lines = [
                f"# {sess['title']}",
                "",
                f"- **Session ID:** `{sess['session_id']}`",
                f"- **Workspace:** `{sess['workspace_root']}`",
                f"- **Exported:** {dt_str}",
                f"- **Messages:** {sess['message_count']}",
                "",
                "---",
                "",
            ]

            for entry in sess["chat_ui_log"]:
                role = entry.get("role", "assistant")
                if role == "user":
                    lines.append("### User")
                    lines.append("")
                    lines.append(str(entry.get("content") or "").strip())
                    lines.append("")
                else:
                    speed = entry.get("tokens_per_sec")
                    meta_suffix = f" ({speed} tok/s)" if speed else ""
                    lines.append(f"### Feral{meta_suffix}")
                    lines.append("")
                    think = str(entry.get("think") or "").strip()
                    if think:
                        lines.append("<details>")
                        lines.append("<summary>Thought process</summary>")
                        lines.append("")
                        lines.append(think)
                        lines.append("")
                        lines.append("</details>")
                        lines.append("")
                    tc = entry.get("tool_call")
                    if isinstance(tc, dict):
                        lines.append(f"**Tool call:** `{tc.get('name')}`")
                        lines.append("```json")
                        lines.append(json.dumps(tc.get("arguments", {}), indent=2, ensure_ascii=False))
                        lines.append("```")
                        obs = str(entry.get("tool_observation") or "").strip()
                        if obs:
                            lines.append("<details>")
                            lines.append("<summary>Tool output</summary>")
                            lines.append("")
                            lines.append("```text")
                            lines.append(obs[:3000])
                            lines.append("```")
                            lines.append("</details>")
                        lines.append("")
                    vf = entry.get("vision_frame")
                    if isinstance(vf, dict) and vf.get("url"):
                        lines.append(f"> Captured browser view: [{vf.get('title') or vf['url']}]({vf['url']})")
                        lines.append("")
                    content = str(entry.get("content") or "").strip()
                    if content:
                        lines.append(content)
                        lines.append("")
                lines.append("---")
                lines.append("")

            return "\n".join(lines).strip() + "\n"

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


def _self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test_sessions.sqlite"
        store = SessionStore(db)
        s1 = store.get_or_create_active_session("SYS", "E:/repo")
        assert s1["title"] == "New thread"
        store.save_session_state(
            s1["session_id"],
            [{"role": "system", "content": "SYS"}, {"role": "user", "content": "/research FastAPI SSE streaming"}],
            [
                {"id": 1, "role": "user", "content": "/research FastAPI SSE streaming"},
                {"id": 2, "role": "assistant", "think": "Checking SSE docs", "content": "FastAPI supports StreamingResponse.", "tokens_per_sec": 14.1},
            ],
            thinking_mode="deep",
        )
        s1_reloaded = store.get_session(s1["session_id"])
        assert s1_reloaded is not None and s1_reloaded["title"] == "Research: FastAPI SSE streaming"

        s2 = store.create_session("SYS", "E:/repo")
        store.update_session_meta(s1["session_id"], title="Pinned FastAPI Notes", pinned=True)
        listed = store.list_sessions()
        assert len(listed) == 2 and listed[0]["session_id"] == s1["session_id"] and listed[0]["pinned"] is True

        md = store.export_session_markdown(s1["session_id"])
        assert "# Pinned FastAPI Notes" in md and "Thought process" in md and "14.1 tok/s" in md
        store.close()

        # Reboot persistence check
        store2 = SessionStore(db)
        active = store2.get_or_create_active_session("SYS", "E:/repo")
        assert active["session_id"] == s2["session_id"]
        next_active = store2.delete_session(s2["session_id"], "SYS", "E:/repo")
        assert next_active["session_id"] == s1["session_id"]
        store2.close()
        print("session_store.py self-test: PASS")


if __name__ == "__main__":
    _self_test()
