"""Produce a Nitro attestation document from inside the enclave.

Real path: the Nitro Security Module (`/dev/nsm`) signs a document (CBOR/COSE_Sign1, ES384) over the
enclave's PCRs (its measurement) plus a caller nonce and `user_data` (we put the committed model hash
there). Only genuine Nitro hardware can produce this — that's the whole point.

Dev path (VEIL_TEE_DEV=1, no enclave): a synthetic doc of the exact format, signed by a throwaway
P-384 chain, so the host↔enclave↔client PLUMBING can be tested locally. It is explicitly NOT trusted
(its root is not AWS's) — it only exercises the wiring, never the security claim.
"""

from __future__ import annotations

import datetime
import os

import cbor2

DEV_PCR0 = b"\xde" * 48   # a fixed fake "measurement" for local plumbing tests only
_dev_chain = None


def in_enclave() -> bool:
    return os.path.exists("/dev/nsm")


def attest(nonce: bytes, user_data: bytes = None) -> bytes:
    if in_enclave():
        return _nsm_attest(nonce, user_data)
    if os.environ.get("VEIL_TEE_DEV"):
        return _dev_attest(nonce, user_data)
    raise RuntimeError(
        "no /dev/nsm — real attestation requires a Nitro enclave. "
        "Set VEIL_TEE_DEV=1 to exercise the (untrusted) plumbing locally."
    )


def _nsm_attest(nonce: bytes, user_data: bytes) -> bytes:
    """Real Nitro NSM attestation via libnsm (present in the enclave image)."""
    import ctypes

    lib = ctypes.CDLL("libnsm.so")
    fd = lib.nsm_lib_init()
    if fd < 0:
        raise RuntimeError("nsm_lib_init failed")
    buf = ctypes.create_string_buffer(16 * 1024)
    buf_len = ctypes.c_uint32(len(buf))
    rc = lib.nsm_get_attestation_doc(
        fd,
        user_data or b"", len(user_data or b""),
        nonce, len(nonce),
        None, 0,                     # no public key
        buf, ctypes.byref(buf_len),
    )
    if rc != 0:
        raise RuntimeError(f"nsm_get_attestation_doc failed rc={rc}")
    return buf.raw[: buf_len.value]


# --- dev-only synthetic document (plumbing tests) --------------------------------
def _dev_certs():
    global _dev_chain
    if _dev_chain is None:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec

        def mk(cn, iss_cert=None, iss_key=None):
            k = ec.generate_private_key(ec.SECP384R1())
            subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
            b = (x509.CertificateBuilder().subject_name(subj)
                 .issuer_name(subj if iss_cert is None else iss_cert.subject)
                 .public_key(k.public_key()).serial_number(x509.random_serial_number())
                 .not_valid_before(datetime.datetime(2023, 1, 1))
                 .not_valid_after(datetime.datetime(2035, 1, 1)))
            return b.sign(iss_key or k, hashes.SHA384()), k

        root, rk = mk("VEIL DEV ROOT (NOT AWS)")
        leaf, lk = mk("veil-dev-enclave", root, rk)
        _dev_chain = (root, leaf, lk)
    return _dev_chain


def dev_root_der() -> bytes:
    from cryptography.hazmat.primitives.serialization import Encoding
    return _dev_certs()[0].public_bytes(Encoding.DER)


def _dev_attest(nonce: bytes, user_data: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from cryptography.hazmat.primitives.serialization import Encoding

    root, leaf, leaf_key = _dev_certs()
    doc = {
        "module_id": "dev-enclave", "timestamp": 1_700_000_000, "digest": "SHA384",
        "pcrs": {0: DEV_PCR0},
        "certificate": leaf.public_bytes(Encoding.DER),
        "cabundle": [root.public_bytes(Encoding.DER)],
        "public_key": None, "user_data": user_data, "nonce": nonce,
    }
    protected = cbor2.dumps({1: -35})
    payload = cbor2.dumps(doc)
    r, s = decode_dss_signature(leaf_key.sign(cbor2.dumps(["Signature1", protected, b"", payload]),
                                              ec.ECDSA(hashes.SHA384())))
    sig = r.to_bytes(48, "big") + s.to_bytes(48, "big")
    return cbor2.dumps(cbor2.CBORTag(18, [protected, {}, payload, sig]))
