import socket

import pytest

from app.ingestion import url_validator


def resolves_to(monkeypatch, *addresses):
    monkeypatch.setattr(
        url_validator.socket,
        "getaddrinfo",
        lambda host, port: [(None, None, None, "", (a, 0)) for a in addresses],
    )


def test_public_address_is_allowed(monkeypatch):
    resolves_to(monkeypatch, "93.184.216.34")
    url_validator.validate_url("https://example.com/page")


@pytest.mark.parametrize(
    "address", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "0.0.0.0", "::1"]
)
def test_internal_addresses_are_blocked(monkeypatch, address):
    resolves_to(monkeypatch, address)
    with pytest.raises(ValueError, match="disallowed address"):
        url_validator.validate_url("http://example.com")


def test_one_private_address_among_public_ones_blocks(monkeypatch):
    resolves_to(monkeypatch, "93.184.216.34", "10.0.0.5")
    with pytest.raises(ValueError):
        url_validator.validate_url("http://example.com")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com", "example.com", "http://"])
def test_bad_scheme_or_host_is_rejected(url):
    with pytest.raises(ValueError):
        url_validator.validate_url(url)


def test_unresolvable_host_is_rejected(monkeypatch):
    def fail(host, port):
        raise socket.gaierror("nope")

    monkeypatch.setattr(url_validator.socket, "getaddrinfo", fail)
    with pytest.raises(ValueError, match="Could not resolve"):
        url_validator.validate_url("http://nope.invalid")
