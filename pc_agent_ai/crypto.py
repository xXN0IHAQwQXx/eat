from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wt
import json
import os
import sys
from dataclasses import dataclass
from typing import Optional, Tuple


class CryptoError(Exception):
    pass


@dataclass(frozen=True)
class EncryptedBlob:
    alg: str  # "dpapi"
    b64: str
    entropy_b64: str


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _raise_last_winerr(prefix: str) -> None:
    err = ctypes.get_last_error()
    raise CryptoError(f"{prefix} (winerr={err})")


def _bytes_to_blob(data: bytes) -> _DATA_BLOB:
    buf = ctypes.create_string_buffer(data)
    blob = _DATA_BLOB()
    blob.cbData = len(data)
    blob.pbData = ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte))
    return blob


def _blob_to_bytes(blob: _DATA_BLOB) -> bytes:
    if not blob.pbData or blob.cbData == 0:
        return b""
    data = ctypes.string_at(blob.pbData, blob.cbData)
    return data


def _crypt32() -> Tuple[ctypes.WinDLL, ctypes.WinDLL]:
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    return crypt32, kernel32


def _protect_dpapi(plaintext: bytes, entropy: bytes) -> bytes:
    crypt32, kernel32 = _crypt32()

    CryptProtectData = crypt32.CryptProtectData
    CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wt.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    CryptProtectData.restype = wt.BOOL

    in_blob = _bytes_to_blob(plaintext)
    entropy_blob = _bytes_to_blob(entropy)
    out_blob = _DATA_BLOB()
    ok = CryptProtectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(entropy_blob),
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        _raise_last_winerr("CryptProtectData failed")

    try:
        protected = _blob_to_bytes(out_blob)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)
    return protected


def _unprotect_dpapi(ciphertext: bytes, entropy: bytes) -> bytes:
    crypt32, kernel32 = _crypt32()

    CryptUnprotectData = crypt32.CryptUnprotectData
    CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wt.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    CryptUnprotectData.restype = wt.BOOL

    in_blob = _bytes_to_blob(ciphertext)
    entropy_blob = _bytes_to_blob(entropy)
    out_blob = _DATA_BLOB()
    desc = wt.LPWSTR()
    ok = CryptUnprotectData(
        ctypes.byref(in_blob),
        ctypes.byref(desc),
        ctypes.byref(entropy_blob),
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        _raise_last_winerr("CryptUnprotectData failed")

    try:
        plaintext = _blob_to_bytes(out_blob)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)
        if desc:
            kernel32.LocalFree(desc)
    return plaintext


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def generate_entropy(length: int = 32) -> bytes:
    if length < 16:
        length = 16
    return os.urandom(length)


def encrypt_api_key_dpapi(api_key: str, entropy: bytes) -> EncryptedBlob:
    if not _is_windows():
        raise CryptoError("DPAPI encryption is only supported on Windows.")
    if not api_key.strip():
        raise CryptoError("API key is empty.")
    ct = _protect_dpapi(api_key.encode("utf-8"), entropy)
    return EncryptedBlob(
        alg="dpapi",
        b64=base64.b64encode(ct).decode("ascii"),
        entropy_b64=base64.b64encode(entropy).decode("ascii"),
    )


def decrypt_api_key_dpapi(blob: EncryptedBlob) -> str:
    if not _is_windows():
        raise CryptoError("DPAPI decryption is only supported on Windows.")
    if blob.alg != "dpapi":
        raise CryptoError(f"Unsupported alg: {blob.alg}")
    ct = base64.b64decode(blob.b64.encode("ascii"))
    entropy = base64.b64decode(blob.entropy_b64.encode("ascii"))
    pt = _unprotect_dpapi(ct, entropy)
    return pt.decode("utf-8", errors="strict")


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(path: str, cfg: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def config_get_encrypted_key(cfg: dict) -> Optional[EncryptedBlob]:
    ek = cfg.get("api_key_encrypted")
    if not isinstance(ek, dict):
        return None
    alg = ek.get("alg")
    b64 = ek.get("b64")
    entropy_b64 = ek.get("entropy_b64")
    if not (isinstance(alg, str) and isinstance(b64, str) and isinstance(entropy_b64, str)):
        return None
    return EncryptedBlob(alg=alg, b64=b64, entropy_b64=entropy_b64)


def config_set_encrypted_key(cfg: dict, blob: EncryptedBlob) -> None:
    cfg["api_key_encrypted"] = {"alg": blob.alg, "b64": blob.b64, "entropy_b64": blob.entropy_b64}

