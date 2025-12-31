from __future__ import annotations

import base64
import sys
from dataclasses import dataclass


class CryptoError(RuntimeError):
    pass


def _is_windows() -> bool:
    return sys.platform.startswith("win")


@dataclass(frozen=True)
class EncryptedSecret:
    b64: str


class WindowsDPAPICrypto:
    """
    Uses Windows DPAPI (user scope) via pywin32.
    - Plaintext is never written to disk.
    - Decryption is only performed at runtime.
    """

    def __init__(self) -> None:
        if not _is_windows():
            raise CryptoError("WindowsDPAPICrypto is only supported on Windows.")
        try:
            import win32crypt  # type: ignore
        except Exception as e:  # pragma: no cover
            raise CryptoError(f"pywin32/win32crypt import failed: {e}") from e
        self._win32crypt = win32crypt

    def encrypt_to_b64(self, plaintext: str) -> EncryptedSecret:
        if plaintext is None:
            raise CryptoError("plaintext is None")
        data = plaintext.encode("utf-8")
        try:
            # (desc, blob) - desc unused
            _desc, blob = self._win32crypt.CryptProtectData(
                data,
                None,
                None,
                None,
                None,
                0,
            )
        except Exception as e:
            raise CryptoError(f"DPAPI encrypt failed: {e}") from e
        b64 = base64.b64encode(blob).decode("ascii")
        return EncryptedSecret(b64=b64)

    def decrypt_from_b64(self, secret: EncryptedSecret) -> str:
        try:
            blob = base64.b64decode(secret.b64.encode("ascii"))
        except Exception as e:
            raise CryptoError(f"Invalid base64 ciphertext: {e}") from e
        try:
            _desc, data = self._win32crypt.CryptUnprotectData(
                blob,
                None,
                None,
                None,
                0,
            )
        except Exception as e:
            raise CryptoError(f"DPAPI decrypt failed: {e}") from e
        try:
            return data.decode("utf-8")
        except Exception as e:
            raise CryptoError(f"Decrypted data decode failed: {e}") from e
