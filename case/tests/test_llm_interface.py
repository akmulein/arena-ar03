"""Only the trusted LiteLLM connection may use the explicit macOS interface."""

import importlib.util
import socket
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def researcher(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "interface_researcher", CASE / "deploy/researcher.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(socket, "if_nametoindex", lambda name: 7 if name == "en0" else 0)
    return module


def test_unset_interface_keeps_normal_network_on_any_platform(researcher, monkeypatch):
    monkeypatch.setattr(researcher.platform, "system", lambda: "Linux")
    original = socket.socket
    with researcher.llm_network(""):
        assert socket.socket is original


@pytest.mark.parametrize(("family", "address", "level", "option"), [
    (socket.AF_INET, ("192.0.2.1", 443), socket.IPPROTO_IP, 25),
    (socket.AF_INET6, ("2001:db8::1", 443, 0, 0), socket.IPPROTO_IPV6, 125),
])
def test_provider_binding_precedes_connect_and_restores_on_error(
    researcher, monkeypatch, family, address, level, option
):
    calls = []

    class FakeSocket:
        def __init__(self, family):
            self.family = family

        def setsockopt(self, *args):
            calls.append(("bind", args))

        def connect(self, destination):
            calls.append(("connect", destination))

        def connect_ex(self, destination):
            calls.append(("connect_ex", destination))
            return 0

    monkeypatch.setattr(socket, "socket", FakeSocket)
    def resolve(*args, **kwargs):
        return [(family, socket.SOCK_STREAM, 6, "", address)]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    with pytest.raises(RuntimeError, match="interrupted"):
        with researcher.llm_network("en0"):
            socket.getaddrinfo("litellm-backend.deeppavlov.ai", 443)
            stream = socket.socket(family)
            stream.connect(address)
            assert calls == [("bind", (level, option, 7)), ("connect", address)]
            calls.clear()
            assert stream.connect_ex(address) == 0
            assert calls == [("bind", (level, option, 7)), ("connect_ex", address)]
            calls.clear()
            # Other HTTPS endpoints, operator HTTP and Docker's Unix socket retain their routes.
            stream.connect(("198.51.100.8", 443))
            stream.connect(("127.0.0.1", 8799))
            socket.socket(socket.AF_UNIX).connect("/tmp/docker.sock")
            assert all(call[0] != "bind" for call in calls)
            calls.clear()
            # Capture each real DNS result; subsequent answers may contain different addresses.
            fresh = ("192.0.2.2", 443) if family == socket.AF_INET else ("2001:db8::2", 443, 0, 0)
            address = fresh
            socket.getaddrinfo("litellm-backend.deeppavlov.ai", 443)
            stream.connect(fresh)
            assert calls[0] == ("bind", (level, option, 7))
            raise RuntimeError("interrupted")
    assert socket.socket is FakeSocket
    assert socket.getaddrinfo is resolve


def test_interface_errors_never_fall_back_to_vpn(researcher, monkeypatch):
    original = socket.socket
    monkeypatch.setattr(researcher.platform, "system", lambda: "Linux")
    with pytest.raises(ValueError, match="macOS"):
        with researcher.llm_network("en0"):
            pytest.fail("unsupported platform")
    assert socket.socket is original
    monkeypatch.setattr(researcher.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="interface"):
        with researcher.llm_network("missing"):
            pytest.fail("missing interface")
    assert socket.socket is original


def test_unknown_interface_handles_real_oserror(researcher, monkeypatch):
    original = socket.socket

    def missing(name):
        raise OSError("No interface with this name")

    monkeypatch.setattr(socket, "if_nametoindex", missing)
    with pytest.raises(ValueError, match="Unknown LLM network interface"):
        with researcher.llm_network("missing"):
            pytest.fail("missing interface")
    assert socket.socket is original
