"""
Zero-dependency RFC 8032 Ed25519 signing & verification for ``.cadpkg`` packages,
plus a host-owned trusted public keyring for authors and community libraries.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from cad.core.common.paths import CADPaths


PRIVATE_KEY_FORMAT = "sanchousf/ai-toolkit/cad/ed25519-private-key"
PUBLIC_KEY_PREFIX = "cadpub1:"
SIGNATURE_ALGORITHM = "ed25519"


# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 (zero external dependencies)
# ---------------------------------------------------------------------------

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_BY = (4 * pow(5, -1, _P)) % _P


def _recover_x(y: int, sign: int) -> Optional[int]:
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, -1, _P) % _P
    if x2 == 0:
        return 0 if sign == 0 else None
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BX = _recover_x(_BY, 0)
assert _BX is not None
_B = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL = (0, 1, 1, 0)


def _point_add(p1: Tuple[int, int, int, int], p2: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(s: int, p: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    q = _NEUTRAL
    while s > 0:
        if s & 1:
            q = _point_add(q, p)
        p = _point_add(p, p)
        s >>= 1
    return q


def _point_compress(p: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = pow(z, -1, _P)
    x = (x * zi) % _P
    y = (y * zi) % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _point_decompress(data: bytes) -> Optional[Tuple[int, int, int, int]]:
    if len(data) != 32:
        return None
    y_int = int.from_bytes(data, "little")
    sign = y_int >> 255
    y = y_int & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _secret_expand(seed: bytes) -> Tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes.")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def ed25519_public_key_from_seed(seed: bytes) -> bytes:
    """
    Derive the 32-byte Ed25519 public key from a 32-byte private seed.

    Args:
        seed: 32-byte Ed25519 private seed.
    """
    a, _ = _secret_expand(seed)
    return _point_compress(_point_mul(a, _B))


def ed25519_keygen() -> Tuple[bytes, bytes]:
    """Generate a fresh ``(32-byte private seed, 32-byte public key)`` Ed25519 keypair."""
    seed = secrets.token_bytes(32)
    return seed, ed25519_public_key_from_seed(seed)


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    """
    Produce a deterministic 64-byte RFC 8032 Ed25519 signature.

    Args:
        seed: 32-byte Ed25519 private seed.
        message: Raw message bytes (or warning message string).
    """
    a, prefix = _secret_expand(seed)
    pub = _point_compress(_point_mul(a, _B))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _point_compress(_point_mul(r, _B))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """
    Verify a 64-byte RFC 8032 Ed25519 signature against a 32-byte public key.

    Args:
        public_key: 32-byte compressed Ed25519 public key.
        message: Raw message bytes (or warning message string).
        signature: 64-byte raw Ed25519 signature to verify.
    """
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _point_decompress(public_key)
    r_pt = _point_decompress(signature[:32])
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _L
    lhs = _point_mul(s, _B)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    return hmac.compare_digest(_point_compress(lhs), _point_compress(rhs))


# ---------------------------------------------------------------------------
# Key Encoding, Files, & Host-Owned Trusted Public Keyring
# ---------------------------------------------------------------------------

def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(text: str) -> bytes:
    s = text.strip()
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def compute_key_id(public_key: bytes) -> str:
    """
    Return a short deterministic 16-hex-char fingerprint for a 32-byte public key.

    Args:
        public_key: 32-byte compressed Ed25519 public key.
    """
    return hashlib.sha256(public_key).hexdigest()[:16]


def encode_public_key(public_key: bytes) -> str:
    """
    Encode a 32-byte Ed25519 public key into ``cadpub1:<base64url>`` format.

    Args:
        public_key: 32-byte compressed Ed25519 public key.
    """
    if len(public_key) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes.")
    return f"{PUBLIC_KEY_PREFIX}{_b64u_encode(public_key)}"


def decode_public_key(text: str) -> bytes:
    """
    Decode and validate a ``cadpub1:<base64url>`` (or raw base64url) Ed25519 public key.

    Args:
        text: Encoded public key string (``cadpub1:<base64url>`` or raw base64url).
    """
    s = text.strip()
    if s.startswith(PUBLIC_KEY_PREFIX):
        s = s[len(PUBLIC_KEY_PREFIX):]
    raw = _b64u_decode(s)
    if len(raw) != 32 or _point_decompress(raw) is None:
        raise ValueError("Invalid Ed25519 public key.")
    return raw


def resolve_keypair_paths(
    output_prefix: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Path]:
    """
    Resolve ``(private_key_path, public_key_path)``.

    When ``output_prefix`` is ``None``, returns ``<app_data>/.cadkey.json`` and ``<app_data>/.cadpub``.
    Otherwise strips any trailing ``.cadkey.json`` / ``.cadpub`` suffix and returns
    ``(<prefix>.cadkey.json, <prefix>.cadpub)``.

    Args:
        output_prefix: Optional base path prefix without extension (defaults to ``~/.cad/.cadkey.json`` and ``~/.cad/.cadpub``).
    """
    if output_prefix is None or not str(output_prefix).strip():
        return CADPaths.default_private_key_path(), CADPaths.default_public_key_path()
    base = Path(output_prefix).expanduser().resolve()
    name = base.name
    if name.endswith(CADPaths.DEFAULT_PRIVATE_KEY_FILE):
        stem = name[: -len(CADPaths.DEFAULT_PRIVATE_KEY_FILE)]
    elif name.endswith(CADPaths.DEFAULT_PUBLIC_KEY_FILE):
        stem = name[: -len(CADPaths.DEFAULT_PUBLIC_KEY_FILE)]
    else:
        stem = name
    priv_path = base.with_name(f"{stem}{CADPaths.DEFAULT_PRIVATE_KEY_FILE}")
    pub_path = base.with_name(f"{stem}{CADPaths.DEFAULT_PUBLIC_KEY_FILE}")
    return priv_path, pub_path


def resolve_signing_key_file(key_arg: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolve a signing key argument (``None`` -> default app-data ``.cadkey.json``; prefix or full file path).

    Args:
        key_arg: Optional CLI key path argument (or ``None`` to resolve the default signing key).
    """
    if key_arg is None or not str(key_arg).strip():
        return CADPaths.default_private_key_path()
    cand = Path(key_arg).expanduser().resolve()
    if cand.is_file():
        return cand
    prefixed = cand.with_name(f"{cand.name}{CADPaths.DEFAULT_PRIVATE_KEY_FILE}")
    if prefixed.is_file():
        return prefixed
    return cand


def generate_keypair_files(
    output_prefix: Optional[Union[str, Path]] = None,
    *,
    name: Optional[str] = None,
    overwrite: bool = False,
) -> Tuple[Path, Path, str, str]:
    """
    Generate an Ed25519 signing keypair on disk.

    When ``output_prefix`` is ``None``, writes ``.cadkey.json`` and ``.cadpub`` inside
    host app-data (``CADPaths.app_data_dir()``). Otherwise writes ``<prefix>.cadkey.json``
    and ``<prefix>.cadpub``. Fails with ``FileExistsError`` unless ``overwrite=True``.

    Returns ``(private_key_path, public_key_path, key_id, encoded_public_key)``.

    Args:
        output_prefix: Optional base path prefix without extension (defaults to ``~/.cad/.cadkey.json`` and ``~/.cad/.cadpub``).
        name: Display name for the project, package, scene, or trusted key.
        overwrite: If ``True``, overwrite existing keypair files; otherwise raise ``FileExistsError``.
    """
    priv_path, pub_path = resolve_keypair_paths(output_prefix)
    if not overwrite:
        if priv_path.exists():
            raise FileExistsError(f"Signature key already exists: {priv_path}")
        if pub_path.exists():
            raise FileExistsError(f"Public key file already exists: {pub_path}")
    priv_path.parent.mkdir(parents=True, exist_ok=True)

    seed, pub = ed25519_keygen()
    key_id = compute_key_id(pub)
    pub_str = encode_public_key(pub)
    fallback_label = (
        Path(output_prefix).expanduser().name
        if output_prefix is not None and str(output_prefix).strip()
        else "default"
    )
    label = (name or fallback_label).strip() or "default"

    priv_payload = {
        "format": PRIVATE_KEY_FORMAT,
        "schema_version": 1,
        "algorithm": SIGNATURE_ALGORITHM,
        "key_id": key_id,
        "name": label,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "private_key": _b64u_encode(seed),
        "public_key": pub_str,
    }
    priv_path.write_text(json.dumps(priv_payload, indent=2), encoding="utf-8")
    try:
        os.chmod(priv_path, 0o600)
    except OSError:
        pass
    pub_path.write_text(f"{pub_str}\n", encoding="utf-8")
    return priv_path, pub_path, key_id, pub_str


def sign_content_digest(
    content_digest: str,
    private_key_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Sign a ``manifest.json`` ``content_digest`` hex string using a ``.cadkey.json`` private key.

    Args:
        content_digest: Canonical SHA-256 hex digest of the package's ``file_hashes``.
        private_key_path: Path to a ``.cadkey.json`` private key file (or ``None`` to use the default key).
    """
    kp = resolve_signing_key_file(private_key_path)
    if not kp.is_file():
        hint = " Run `cad trust new-signature` to create your default signing key." if private_key_path is None else ""
        raise FileNotFoundError(f"Private signing key not found: {kp}.{hint}")
    data = json.loads(kp.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != PRIVATE_KEY_FORMAT:
        raise ValueError(f"Not a valid CAD Ed25519 private key file: {kp}")
    seed = _b64u_decode(str(data["private_key"]))
    pub = ed25519_public_key_from_seed(seed)
    key_id = compute_key_id(pub)
    msg = f"cadpkg-v1:{content_digest}".encode("utf-8")
    sig = ed25519_sign(seed, msg)
    return {
        "algorithm": SIGNATURE_ALGORITHM,
        "key_id": key_id,
        "signer": str(data.get("name") or key_id),
        "value": _b64u_encode(sig),
    }


def _load_keyring(keyring_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    path = keyring_path or CADPaths.trusted_keys_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("keys"), dict):
            return dict(data["keys"])
    except Exception:
        pass
    return {}


def _save_keyring(keys: Dict[str, Dict[str, Any]], keyring_path: Optional[Path] = None) -> Path:
    path = keyring_path or CADPaths.trusted_keys_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = CADPaths.temp_file_for(path)
    tmp.write_text(json.dumps({"schema_version": 1, "keys": keys}, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def add_trusted_key(
    name: str,
    public_key_or_file: Union[str, Path],
    *,
    keyring_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Add an author or community library Ed25519 public key to the host-owned keyring.

    Args:
        name: Display name for the project, package, scene, or trusted key.
        public_key_or_file: Path to a ``.cadpub`` file or a raw ``cadpub1:<base64url>`` public key string.
        keyring_path: Optional override path to the host-owned trusted public keyring JSON file.
    """
    label = str(name).strip()
    if not label:
        raise ValueError("Key name must be non-empty.")

    raw_arg = str(public_key_or_file).strip()
    cand_path = Path(raw_arg).expanduser()
    if cand_path.is_file():
        pub_text = cand_path.read_text(encoding="utf-8").strip()
        if pub_text.startswith("{"):
            parsed = json.loads(pub_text)
            if isinstance(parsed, dict) and "public_key" in parsed:
                pub_text = str(parsed["public_key"])
    else:
        pub_text = raw_arg

    pub_bytes = decode_public_key(pub_text)
    key_id = compute_key_id(pub_bytes)
    encoded = encode_public_key(pub_bytes)

    keys = _load_keyring(keyring_path=keyring_path)
    entry = {
        "name": label,
        "key_id": key_id,
        "algorithm": SIGNATURE_ALGORITHM,
        "public_key": encoded,
        "added_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    keys[key_id] = entry
    _save_keyring(keys, keyring_path=keyring_path)
    return entry


def remove_trusted_key(
    name_or_key_id: str,
    *,
    keyring_path: Optional[Path] = None,
) -> bool:
    """
    Remove a trusted public key by ``key_id`` or ``name``.

    Args:
        name_or_key_id: Display name or 16-char ``key_id`` fingerprint of the trusted key to remove.
        keyring_path: Optional override path to the host-owned trusted public keyring JSON file.
    """
    query = str(name_or_key_id).strip()
    keys = _load_keyring(keyring_path=keyring_path)
    if query in keys:
        del keys[query]
        _save_keyring(keys, keyring_path=keyring_path)
        return True
    for kid, entry in list(keys.items()):
        if str(entry.get("name", "")).strip() == query:
            del keys[kid]
            _save_keyring(keys, keyring_path=keyring_path)
            return True
    return False


def list_trusted_keys(*, keyring_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Return all trusted public keys sorted by name.

    Args:
        keyring_path: Optional override path to the host-owned trusted public keyring JSON file.
    """
    keys = _load_keyring(keyring_path=keyring_path)
    return sorted(keys.values(), key=lambda e: (str(e.get("name", "")).lower(), str(e.get("key_id", ""))))


def verify_manifest_signature(
    content_digest: str,
    signature: Any,
    *,
    keyring_path: Optional[Path] = None,
) -> Tuple[str, Optional[str]]:
    """
    Verify a ``manifest.json["signature"]`` dict against the host-owned trusted keyring.

    Returns ``(status, trusted_key_name)`` where ``status`` is:
    - ``"unsigned"``: no signature present
    - ``"verified"``: valid Ed25519 signature from a trusted key in the host keyring
    - ``"signed_unverified"``: well-formed signature, but ``key_id`` is not in the host keyring
    - ``"invalid"``: malformed signature, wrong algorithm, or cryptographic verification failed

    Args:
        content_digest: Canonical SHA-256 hex digest of the package's ``file_hashes``.
        signature: Signature metadata dictionary from ``manifest.json`` (or ``None`` if unsigned).
        keyring_path: Optional override path to the host-owned trusted public keyring JSON file.
    """
    if not signature:
        return "unsigned", None
    if not isinstance(signature, dict):
        return "invalid", None
    if not content_digest:
        return "invalid", None

    alg = str(signature.get("algorithm", "")).lower()
    key_id = str(signature.get("key_id", "")).strip()
    sig_val = str(signature.get("value", "")).strip()
    if alg != SIGNATURE_ALGORITHM or not key_id or not sig_val:
        return "invalid", None

    try:
        sig_bytes = _b64u_decode(sig_val)
    except Exception:
        return "invalid", None
    if len(sig_bytes) != 64:
        return "invalid", None

    keys = _load_keyring(keyring_path=keyring_path)
    key_entry = keys.get(key_id)
    if key_entry is None:
        return "signed_unverified", None

    try:
        pub_bytes = decode_public_key(str(key_entry["public_key"]))
    except Exception:
        return "invalid", str(key_entry.get("name") or key_id)

    msg = f"cadpkg-v1:{content_digest}".encode("utf-8")
    ok = ed25519_verify(pub_bytes, msg, sig_bytes)
    signer_name = str(key_entry.get("name") or key_id)
    return ("verified" if ok else "invalid"), signer_name


__all__ = [
    "PRIVATE_KEY_FORMAT",
    "PUBLIC_KEY_PREFIX",
    "SIGNATURE_ALGORITHM",
    "ed25519_keygen",
    "ed25519_public_key_from_seed",
    "ed25519_sign",
    "ed25519_verify",
    "compute_key_id",
    "encode_public_key",
    "decode_public_key",
    "resolve_keypair_paths",
    "resolve_signing_key_file",
    "generate_keypair_files",
    "sign_content_digest",
    "add_trusted_key",
    "remove_trusted_key",
    "list_trusted_keys",
    "verify_manifest_signature",
]
