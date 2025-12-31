from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


class CryptoError(RuntimeError):
    pass


def _raise_last_error(prefix: str) -> None:
    err = ctypes.get_last_error()
    raise CryptoError(f"{prefix} (winerr={err})")


def _bytes_to_blob(data: bytes) -> _DATA_BLOB:
    if not data:
        return _DATA_BLOB(0, None)
    buf = (ctypes.c_byte * len(data))()
    ctypes.memmove(buf, data, len(data))
    return _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))


def _blob_to_bytes(blob: _DATA_BLOB) -> bytes:
    if blob.cbData == 0:
        return b""
    out = ctypes.string_at(blob.pbData, blob.cbData)
    return out


def dpapi_encrypt(plaintext: str) -> str:
    """
    Encrypts using Windows DPAPI (Current User).
    Returns base64 string.
    """
    if plaintext is None:
        raise CryptoError("plaintext is None")
    data = plaintext.encode("utf-8")

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    CryptProtectData = crypt32.CryptProtectData
    CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    CryptProtectData.restype = wintypes.BOOL

    LocalFree = kernel32.LocalFree
    LocalFree.argtypes = [ctypes.c_void_p]
    LocalFree.restype = ctypes.c_void_p

    in_blob = _bytes_to_blob(data)
    out_blob = _DATA_BLOB()
    flags = 0  # Current user scope

    ok = CryptProtectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        flags,
        ctypes.byref(out_blob),
    )
    if not ok:
        _raise_last_error("CryptProtectData failed")
    try:
        cipher = _blob_to_bytes(out_blob)
    finally:
        if out_blob.pbData:
            LocalFree(out_blob.pbData)

    return base64.b64encode(cipher).decode("ascii")


def dpapi_decrypt(ciphertext_b64: str) -> str:
    """
    Decrypts base64 DPAPI blob.
    """
    if not ciphertext_b64:
        return ""
    try:
        cipher = base64.b64decode(ciphertext_b64)
    except Exception as e:
        raise CryptoError(f"base64 decode failed: {e}") from e

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    CryptUnprotectData = crypt32.CryptUnprotectData
    CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    CryptUnprotectData.restype = wintypes.BOOL

    LocalFree = kernel32.LocalFree
    LocalFree.argtypes = [ctypes.c_void_p]
    LocalFree.restype = ctypes.c_void_p

    in_blob = _bytes_to_blob(cipher)
    out_blob = _DATA_BLOB()
    flags = 0

    ok = CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        flags,
        ctypes.byref(out_blob),
    )
    if not ok:
        _raise_last_error("CryptUnprotectData failed")
    try:
        plain = _blob_to_bytes(out_blob)
    finally:
        if out_blob.pbData:
            LocalFree(out_blob.pbData)
    return plain.decode("utf-8", errors="strict")

