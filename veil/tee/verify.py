"""Client-side verifier for AWS Nitro Enclaves attestation documents.

A Nitro attestation document is a CBOR + COSE_Sign1 object, ES384 (P-384) signed by a leaf cert whose
chain roots in AWS's Nitro hardware root of trust. Verifying it proves the response came from a genuine
enclave running measured code (the PCRs) — the execution-integrity half of verifiable-confidential
inference (privacy is FHE). This is the hard, real client side; the enclave that *produces* the document
needs Nitro hardware (see docs/tee-attested-spec.md).

verify(cose_bytes, aws_root_der, expected_pcr0=…, expected_nonce=…) -> attestation-doc dict (or raises).
The verification logic here is exercised end to end against a synthetic doc of the exact format
(tests/test_tee_verify.py); wire the real AWS root (AWS_NitroEnclaves_Root-G1) + a real enclave doc to
use it for real.
"""

from __future__ import annotations

import cbor2
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

COSE_ES384 = -35


def _raw_to_der(raw: bytes) -> bytes:
    """COSE ECDSA signatures are raw r||s; cryptography wants DER."""
    n = len(raw) // 2
    return encode_dss_signature(int.from_bytes(raw[:n], "big"), int.from_bytes(raw[n:], "big"))


def _unwrap_cose(cose_bytes: bytes):
    obj = cbor2.loads(cose_bytes)
    if isinstance(obj, cbor2.CBORTag):        # COSE_Sign1 is often tagged (18)
        obj = obj.value
    protected, _unprotected, payload, signature = obj
    return protected, payload, signature


def parse(cose_bytes: bytes) -> dict:
    """Decode (without verifying) the attestation-document payload."""
    _protected, payload, _sig = _unwrap_cose(cose_bytes)
    return cbor2.loads(payload)


def _verify_cose_signature(cose_bytes: bytes, leaf: x509.Certificate) -> None:
    protected, payload, signature = _unwrap_cose(cose_bytes)
    hdr = cbor2.loads(protected) if protected else {}
    if hdr.get(1) != COSE_ES384:
        raise ValueError(f"unexpected COSE alg {hdr.get(1)} (want ES384)")
    sig_structure = cbor2.dumps(["Signature1", protected, b"", payload])
    leaf.public_key().verify(_raw_to_der(signature), sig_structure, ec.ECDSA(hashes.SHA384()))


def _verify_chain(leaf: x509.Certificate, cabundle_der: list, aws_root: x509.Certificate) -> None:
    # cabundle is root-first; the full chain is cabundle + [leaf], each signed by its predecessor.
    chain = [x509.load_der_x509_certificate(c) for c in cabundle_der] + [leaf]
    root_fp = aws_root.fingerprint(hashes.SHA256())
    if chain[0].fingerprint(hashes.SHA256()) != root_fp:
        raise ValueError("attestation chain does not root in the trusted AWS Nitro root")
    for issuer, cert in zip(chain, chain[1:]):
        issuer.public_key().verify(
            cert.signature, cert.tbs_certificate_bytes,
            ec.ECDSA(cert.signature_hash_algorithm),
        )


def verify(cose_bytes: bytes, aws_root_der: bytes, expected_pcr0: bytes = None,
           expected_nonce: bytes = None) -> dict:
    """Fully verify a Nitro attestation document. Returns the attestation-doc dict, or raises."""
    doc = parse(cose_bytes)
    leaf = x509.load_der_x509_certificate(doc["certificate"])
    aws_root = x509.load_der_x509_certificate(aws_root_der)

    _verify_chain(leaf, doc.get("cabundle", []), aws_root)       # genuine enclave hardware root
    _verify_cose_signature(cose_bytes, leaf)                     # doc really signed by that enclave

    pcrs = doc.get("pcrs", {})
    if expected_pcr0 is not None and pcrs.get(0) != expected_pcr0:
        raise ValueError("PCR0 mismatch — enclave is not running the committed image")
    if expected_nonce is not None and doc.get("nonce") != expected_nonce:
        raise ValueError("nonce mismatch — attestation is not fresh (possible replay)")
    return doc
