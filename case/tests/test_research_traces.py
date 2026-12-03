"""Durable native session history uses synthetic agents and an isolated SQLite DB."""

import importlib.util
import json
import signal
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime(monkeypatch):
    spec = importlib.util.spec_from_file_location("trace_researcher", CASE / "deploy/researcher.py")
    researcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(researcher)

    class SessionDB:
        def __init__(self, db_path):
            self.db_path = Path(db_path)
            self.conn = sqlite3.connect(db_path)
            self.conn.execute("CREATE TABLE IF NOT EXISTS sessions(id PRIMARY KEY,parent,config)")
            self.conn.execute("CREATE TABLE IF NOT EXISTS messages(session,body)")

        def create_session(self, session_id, source, **kwargs):
            self.conn.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?)", (
                session_id, kwargs.get("parent_session_id"), json.dumps(kwargs)))
            self.conn.commit()

        def append_messages_batch(self, session_id, messages, **kwargs):
            for message in messages:
                message["_canonical_row"] = "native-stamp"
            self.conn.executemany("INSERT INTO messages VALUES(?,?)", [
                (session_id, json.dumps(message)) for message in messages])
            self.conn.commit()
            return len(messages)

        def append_message(self, session_id, role, content=None, **kwargs):
            return self.append_messages_batch(session_id, [{"role": role, "content": content}])

        def get_messages_as_conversation(self, session_id, **kwargs):
            parent = self.conn.execute(
                "SELECT parent FROM sessions WHERE id=?", (session_id,)).fetchone()
            history = (
                self.get_messages_as_conversation(parent[0], **kwargs)
                if parent and parent[0] else []
            )
            return history + [json.loads(row[0]) for row in self.conn.execute(
                "SELECT body FROM messages WHERE session=?", (session_id,))]

        def close(self):
            self.conn.close()

        def export_all(self, **kwargs):
            return [{"id": row[0], "parent_session_id": row[1], "messages": [
                json.loads(message[0]) for message in self.conn.execute(
                    "SELECT body FROM messages WHERE session=?", (row[0],))]}
                for row in self.conn.execute("SELECT id,parent FROM sessions")]

    initialized = []

    class Agent:
        def __init__(self, **kwargs):
            self.session_id = f"session-{len(initialized)}"
            self._session_db = kwargs.get("session_db")
            self._parent_session_id = kwargs.get("parent_session_id")
            self.platform = kwargs.get("platform")
            self.received_history = None
            self._persist_disabled = False
            initialized.append(self)
            if self._session_db:
                self._session_db.create_session(
                    self.session_id, "synthetic", parent_session_id=self._parent_session_id,
                    model_config={"api_key": kwargs.get("api_key")})

        def _flush_messages_to_session_db(self, messages, *args, **kwargs):
            if getattr(self, "fail_flush", False):
                return False
            self._session_db.append_messages_batch(self.session_id, messages)
            return True

        def run_conversation(self, prompt, *, conversation_history=None, **kwargs):
            self.received_history = conversation_history
            messages = [{"role": "user", "content": prompt}, {
                "role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "terminal", "arguments": "echo synthetic"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "synthetic"}]
            self._flush_messages_to_session_db(messages)
            return {"completed": True, "messages": messages}

    state = SimpleNamespace(check=lambda: None)
    native = SimpleNamespace(install=lambda *args, **kwargs: state)
    monkeypatch.setitem(sys.modules, "integrations.hermes.runtime", native)
    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=Agent))
    monkeypatch.setitem(sys.modules, "hermes_state", SimpleNamespace(SessionDB=SessionDB))
    return SimpleNamespace(researcher=researcher, native=native, state=state,
                           Agent=Agent, SessionDB=SessionDB, initialized=initialized)


def test_root_and_delegates_persist_tools_without_credentials(runtime, tmp_path):
    secret = "synthetic-key-never-save"
    home, manifest = tmp_path / "home", tmp_path / "private/researcher/run-first.json"
    original_init = runtime.Agent.__init__
    with runtime.researcher.research_sessions(
        home, manifest, api_key=secret, usage_path=manifest.with_name("usage-first.json")
    ) as run:
        runtime.native.install()
        root = runtime.Agent(api_key=secret)
        result = root.run_conversation("implement a hypothesis")
        assert result["messages"][0]["_canonical_row"] == "native-stamp"
        child_db = runtime.SessionDB(home / "state.db")
        child = runtime.Agent(session_db=child_db, platform="subagent",
                              parent_session_id=root.session_id, api_key=secret)
        child.run_conversation("review it")
        child_db.close()
        run["status"] = "finished"
    saved = json.loads(manifest.read_text())
    assert saved["status"] == "finished"
    assert saved["root_session_id"] == root.session_id
    assert set(saved["session_ids"]) == {root.session_id, child.session_id}
    assert runtime.Agent.__init__ is original_init
    assert secret.encode() not in (home / "state.db").read_bytes()
    assert secret not in manifest.read_text()
    with sqlite3.connect(home / "state.db") as db:
        messages = [json.loads(row[0]) for row in db.execute("SELECT body FROM messages")]
        assert {row["role"] for row in messages} == {"user", "assistant", "tool"}
        parent = db.execute(
            "SELECT parent FROM sessions WHERE id=?", (child.session_id,)).fetchone()[0]
        assert parent == root.session_id


def test_interrupted_run_is_retained_and_next_root_resumes_native_history(runtime, tmp_path):
    home, directory = tmp_path / "home", tmp_path / "private/researcher"
    first = directory / "run-first.json"
    with pytest.raises(KeyboardInterrupt):
        with runtime.researcher.research_sessions(
            home, first, api_key="synthetic", usage_path=directory / "usage-first.json"
        ):
            runtime.native.install()
            root = runtime.Agent()
            root.run_conversation("previous method")
            terminate = signal.getsignal(signal.SIGTERM)
            assert callable(terminate)
            terminate(signal.SIGTERM, None)
    assert json.loads(first.read_text())["status"] == "interrupted"
    second = directory / "run-second.json"
    with runtime.researcher.research_sessions(
        home, second, api_key="synthetic", usage_path=directory / "usage-second.json"
    ) as run:
        runtime.native.install()
        resumed = runtime.Agent()
        resumed.run_conversation("continue from the journal")
        assert resumed._parent_session_id == root.session_id
        assert resumed.received_history[0]["content"] == "previous method"
        run["status"] = "finished"
    assert json.loads(second.read_text())["resume_from"] == root.session_id


def test_lost_native_history_blocks_more_model_calls(runtime, tmp_path):
    output = tmp_path / "private/researcher/run-broken.json"
    with pytest.raises(RuntimeError, match="persist"):
        with runtime.researcher.research_sessions(
            tmp_path / "home", output, api_key="synthetic",
            usage_path=output.with_name("usage-broken.json")
        ):
            runtime.native.install()
            root = runtime.Agent()
            root.fail_flush = True
            root.run_conversation("must be durable")
            with pytest.raises(RuntimeError, match="persist"):
                runtime.state.check()
    assert json.loads(output.read_text())["status"] == "failed"


def test_unflushed_root_does_not_hide_previous_committed_history(runtime, tmp_path):
    home, directory = tmp_path / "home", tmp_path / "private/researcher"
    with runtime.researcher.research_sessions(
        home, directory / "run-first.json", api_key="synthetic",
        usage_path=directory / "usage-first.json"
    ) as run:
        runtime.native.install()
        committed = runtime.Agent()
        committed.run_conversation("committed method")
        run["status"] = "finished"
    with pytest.raises(KeyboardInterrupt):
        with runtime.researcher.research_sessions(
            home, directory / "run-empty.json", api_key="synthetic",
            usage_path=directory / "usage-empty.json"
        ):
            runtime.native.install()
            runtime.Agent()
            raise KeyboardInterrupt
    with runtime.researcher.research_sessions(
        home, directory / "run-resume.json", api_key="synthetic",
        usage_path=directory / "usage-resume.json"
    ) as run:
        runtime.native.install()
        root = runtime.Agent()
        root.run_conversation("continue")
        assert root._parent_session_id == committed.session_id
        assert root.received_history[0]["content"] == "committed method"
        run["status"] = "finished"


def test_operator_exports_native_history_without_a_model_key(runtime, tmp_path, monkeypatch):
    monkeypatch.delenv(runtime.researcher.API_KEY_ENV, raising=False)
    assert runtime.researcher.export_traces(tmp_path)["sessions"] == 0
    home = tmp_path / "private/researcher-home"
    output = tmp_path / "private/researcher/run-first.json"
    with runtime.researcher.research_sessions(
        home, output, api_key="synthetic", usage_path=output.with_name("usage-first.json")
    ) as run:
        runtime.native.install()
        runtime.Agent().run_conversation("a recorded hypothesis")
        run["status"] = "finished"
    result = runtime.researcher.export_traces(tmp_path)
    assert result["exported"] and result["sessions"] == 1
    export = Path(result["path"])
    assert export.is_relative_to(tmp_path / "private")
    assert export.stat().st_mode & 0o777 == 0o600
    assert json.loads(export.read_text())["sessions"][0]["messages"][0]["content"] == (
        "a recorded hypothesis"
    )


def test_fresh_context_keeps_old_transcripts_and_resumes_new_chain(runtime, tmp_path):
    home, directory = tmp_path / "home", tmp_path / "private/researcher"
    for name, fresh in (("old", False), ("clean", True), ("next", False)):
        manifest = directory / f"run-{name}.json"
        with runtime.researcher.research_sessions(
            home, manifest, api_key="synthetic", usage_path=directory / f"usage-{name}.json",
            fresh_context=fresh,
        ) as run:
            runtime.native.install()
            root = runtime.Agent()
            root.run_conversation(name)
            if name == "clean":
                assert root._parent_session_id is None
                assert root.received_history is None
                assert run["resume_from"] is None
            elif name == "next":
                assert root.received_history[0]["content"] == "clean"
                assert all(row.get("content") != "old" for row in root.received_history)
            run["status"] = "finished"
    database = runtime.SessionDB(home / "state.db")
    try:
        sessions = database.export_all()
        assert [item["messages"][0]["content"] for item in sessions] == ["old", "clean", "next"]
    finally:
        database.close()
    assert (directory / "run-old.json").is_file()
