from __future__ import annotations

import base64
import hashlib
import os
import platform
from dataclasses import dataclass
from typing import Literal, Optional


EncType = Literal["dpapi", "portable_v1"]


@dataclass(frozen=True)
class EncryptedBlob:
    enc_type: EncType
    b64: str


def _is_windows() -> bool:
    return platform.system().lower() == "windows"


def _dpapi_encrypt(plaintext: bytes) -> bytes:
    import win32crypt  # type: ignore

    # Use user-scoped DPAPI. This ties the secret to the current Windows user profile.
    # CryptProtectData returns (description, encrypted_bytes)
    return win32crypt.CryptProtectData(plaintext, None, None, None, None, 0)[1]


def _dpapi_decrypt(ciphertext: bytes) -> bytes:
    import win32crypt  # type: ignore

    return win32crypt.CryptUnprotectData(ciphertext, None, None, None, 0)[1]


def _portable_key_v1() -> bytes:
    """
    Portable fallback (non-Windows dev environments). Still never stores plaintext.
    This is weaker than DPAPI and is only intended for local dev/test.
    """
    user = (os.environ.get("USERNAME") or os.environ.get("USER") or "user").encode("utf-8")
    home = os.path.expanduser("~").encode("utf-8")
    machine = platform.node().encode("utf-8")
    salt = b"pc_agent_ai:portable_v1"
    return hashlib.pbkdf2_hmac("sha256", user + b"|" + home + b"|" + machine, salt, 200_000, dklen=32)


def _portable_encrypt_v1(plaintext: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = _portable_key_v1()
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)
    ct = aesgcm.encrypt(nonce, plaintext, None)
    return nonce + ct


def _portable_decrypt_v1(ciphertext: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = _portable_key_v1()
    aesgcm = AESGCM(key)
    nonce = ciphertext[:12]
    ct = ciphertext[12:]
    return aesgcm.decrypt(nonce, ct, None)


def encrypt_secret(secret: str, preferred: Optional[EncType] = None) -> EncryptedBlob:
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("secret must be a non-empty string")
    secret_bytes = secret.encode("utf-8")

    if preferred is None:
        preferred = "dpapi" if _is_windows() else "portable_v1"

    if preferred == "dpapi":
        if not _is_windows():
            preferred = "portable_v1"
        else:
            blob = _dpapi_encrypt(secret_bytes)
            return EncryptedBlob(enc_type="dpapi", b64=base64.b64encode(blob).decode("ascii"))

    blob = _portable_encrypt_v1(secret_bytes)
    return EncryptedBlob(enc_type="portable_v1", b64=base64.b64encode(blob).decode("ascii"))


def decrypt_secret(blob: EncryptedBlob) -> str:
    raw = base64.b64decode(blob.b64.encode("ascii"))
    if blob.enc_type == "dpapi":
        if not _is_windows():
            raise RuntimeError("DPAPI encrypted secret can only be decrypted on Windows.")
        pt = _dpapi_decrypt(raw)
        return pt.decode("utf-8")
    if blob.enc_type == "portable_v1":
        pt = _portable_decrypt_v1(raw)
        return pt.decode("utf-8")
    raise ValueError(f"Unknown enc_type: {blob.enc_type}")

