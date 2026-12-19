"""Self-signed local TLS certificate generator for secure LAN phone microphone streaming.

Note: Self-signed certificates provide transport encryption only (not CA-verified identity).
"""

from __future__ import annotations

import ipaddress
import os
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def detect_lan_ips() -> list[str]:
    """Return local non-loopback IPv4 addresses, prioritizing the primary outbound LAN IP."""
    ips: list[str] = []

    # Primary outbound interface IP (no packets are transmitted for UDP connect)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            primary = sock.getsockname()[0]
            if primary and not primary.startswith("127.") and primary not in ips:
                ips.append(primary)
    except OSError:
        pass

    # Any additional local interface IPv4 addresses
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            addr = str(info[4][0])
            if addr and not addr.startswith("127.") and not addr.startswith("169.254.") and addr not in ips:
                ips.append(addr)
    except OSError:
        pass

    return ips


def _cert_covers_ips(cert_path: Path, expected_ips: list[str]) -> bool:
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        now = datetime.now(timezone.utc)
        if cert.not_valid_after_utc < now + timedelta(days=7):
            return False
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        present = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        return all(ip in present for ip in expected_ips)
    except Exception:
        return False


def ensure_local_tls_cert(certs_dir: Path) -> tuple[Path, Path, list[str]]:
    """Ensure a valid local self-signed TLS cert+key exists covering localhost and LAN IPs."""
    certs_dir = Path(certs_dir)
    certs_dir.mkdir(parents=True, exist_ok=True)
    cert_path = certs_dir / "local_cert.pem"
    key_path = certs_dir / "local_key.pem"
    lan_ips = detect_lan_ips()
    all_ips = ["127.0.0.1", *lan_ips]

    if cert_path.is_file() and key_path.is_file() and _cert_covers_ips(cert_path, all_ips):
        return cert_path, key_path, lan_ips

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "Audio Security Local LAN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Audio Security Monitor"),
        ]
    )

    san_entries: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for ip_str in all_ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            pass

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path, lan_ips
