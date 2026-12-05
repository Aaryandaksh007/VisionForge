"""Sealed scene manifests.

The reference solution must be able to reconstruct the scene graph inside the
task container, but the agent must not be able to read it.  We therefore ship
the scene as an authenticated, keystream-encrypted blob and keep the key in
``solution/``, which Harbor only copies into the container for oracle runs.

Construction (standard library only, so it works in a bare ``python:3.12-slim``
image):

* key -- 32 random bytes;
* keystream -- HMAC-SHA256(key, counter || info) chained (HKDF-Expand style);
* ciphertext -- plaintext XOR keystream;
* tag -- HMAC-SHA256(key, ciphertext).

This is not a general-purpose crypto library; it is a tamper-evident seal that
keeps a determined agent from reading the ground truth from the image alone.
"""

from __future__ import annotations

import hashlib
import hmac
import os

MAGIC = b"VFSEAL1"
INFO = b"visionforge-scene-v1"


def new_key() -> bytes:
    return os.urandom(32)


def _keystream(key: bytes, length: int) -> bytes:
    blocks = b""
    block = b""
    counter = 1
    while len(blocks) < length:
        block = hmac.new(key, block + INFO + bytes([counter]), hashlib.sha256).digest()
        blocks += block
        counter += 1
    return blocks[:length]


def seal(payload: bytes, key: bytes) -> bytes:
    tag = hmac.new(key, payload, hashlib.sha256).digest()
    stream = _keystream(key, len(payload))
    ciphertext = bytes(a ^ b for a, b in zip(payload, stream))
    return MAGIC + tag + len(payload).to_bytes(8, "big") + ciphertext


def unseal(blob: bytes, key: bytes) -> bytes:
    if not blob.startswith(MAGIC):
        raise ValueError("not a VisionForge sealed manifest")
    offset = len(MAGIC)
    tag = blob[offset:offset + 32]
    offset += 32
    length = int.from_bytes(blob[offset:offset + 8], "big")
    offset += 8
    ciphertext = blob[offset:offset + length]
    if len(ciphertext) != length:
        raise ValueError("truncated sealed manifest")
    stream = _keystream(key, length)
    plaintext = bytes(a ^ b for a, b in zip(ciphertext, stream))
    expected = hmac.new(key, plaintext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("sealed manifest failed integrity check")
    return plaintext
