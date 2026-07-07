"""veil attest — model-integrity attestation for private inference.

FHE hides the DATA from the server. It does nothing about the reverse trust problem: how does the
CLIENT know the server is running the model it claims, and not a swapped / backdoored circuit on
their ciphertext? Today a Veil/Concrete-ML client just trusts the server. Attestation closes part
of that gap: the model author signs a manifest committing to the exact deployment bundle, and the
client verifies (cryptographically) that the client.zip it is about to encrypt under is the
author's committed one, and sees the committed server.zip hash the server declares it runs.

  make_manifest(dir, model, author, key) -> writes a signed manifest.json into the bundle
  verify(manifest, client_zip_bytes, pubkey) -> checks signature + client.zip integrity

HONEST THREAT MODEL (stated plainly, because overclaiming here would be dishonest):
  * GUARANTEED (crypto): the client is encrypting under the author's COMMITTED client.zip params
    (signed), so quantization / crypto params / I/O spec cannot be silently swapped; and the
    manifest — including the committed server.zip hash — is authentically the author's.
  * NOT GUARANTEED: that the server actually EXECUTED that server.zip on your ciphertext. A
    malicious server could serve the correct manifest but run a different (key-compatible) circuit.
    Proving the execution itself is *verifiable FHE* — an open research problem. So this is
    trust-MINIMIZED + transparent (certificate-transparency style), not zero-trust.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)


def _sha256(path_or_bytes) -> str:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return hashlib.sha256(path_or_bytes).hexdigest()
    with open(path_or_bytes, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _canonical(manifest: dict) -> bytes:
    """Deterministic bytes to sign/verify — the manifest minus the signature field."""
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def gen_author_key():
    """Return (private_key, public_key_hex). The author keeps the private key; the pubkey is public."""
    sk = Ed25519PrivateKey.generate()
    pk_hex = sk.public_key().public_bytes_raw().hex()
    return sk, pk_hex


def make_manifest(deployment_dir: str, model: str, author: str, private_key: Ed25519PrivateKey) -> dict:
    """Commit to the exact deployment bundle and sign it. Writes manifest.json into deployment_dir."""
    manifest = {
        "veil_version": "0.1.0",
        "model": model,
        "author": author,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "client_sha256": _sha256(os.path.join(deployment_dir, "client.zip")),
        "server_sha256": _sha256(os.path.join(deployment_dir, "server.zip")),
        "author_pubkey": private_key.public_key().public_bytes_raw().hex(),
    }
    manifest["signature"] = private_key.sign(_canonical(manifest)).hex()
    with open(os.path.join(deployment_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify(manifest: dict, client_zip_bytes: bytes, expected_pubkey: str = None) -> None:
    """Raise if the manifest signature is invalid, the client.zip does not match its commitment, or
    the signing key isn't the expected author. Returns None on success."""
    pubkey_hex = manifest["author_pubkey"]
    if expected_pubkey is not None and pubkey_hex != expected_pubkey:
        raise ValueError("manifest signed by an unexpected author key")
    pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
    try:
        pk.verify(bytes.fromhex(manifest["signature"]), _canonical(manifest))
    except InvalidSignature:
        raise ValueError("manifest signature is invalid")
    if _sha256(client_zip_bytes) != manifest["client_sha256"]:
        raise ValueError("client.zip does not match the signed commitment (tampered params!)")
