import ipaddress
import socket
from urllib.parse import urlparse

ALLOWED_SCHEMES = {"http", "https"}


def validate_url(url: str) -> None:
    """Raises ValueError with a clear message if the URL is not safe to fetch.

    Only allows http/https URLs whose host resolves exclusively to public,
    routable IP addresses. This blocks requests to loopback, private,
    link-local, multicast, reserved, and unspecified addresses -- i.e. SSRF
    attempts against localhost or internal/cloud-metadata infrastructure.

    Known limitation: this resolves the hostname once, here, and the caller
    is expected to connect immediately after. It does not protect against
    DNS rebinding, where the host could resolve to a public IP during this
    check and to a private IP at actual connection time.
    """
    parsed = urlparse(url)

    if parsed.scheme not in ALLOWED_SCHEMES:
        raise ValueError(
            f"URL scheme must be http or https, got '{parsed.scheme or 'none'}' for '{url}'"
        )

    host = parsed.hostname
    if not host:
        raise ValueError(f"URL has no host: '{url}'")

    try:
        addr_infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve host '{host}': {e}")

    if not addr_infos:
        raise ValueError(f"Could not resolve host '{host}': no addresses found")

    for info in addr_infos:
        raw_addr = info[4][0]
        ip = ipaddress.ip_address(raw_addr)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(
                f"URL host '{host}' resolves to a disallowed address ({raw_addr}); "
                "only public hosts may be ingested."
            )
