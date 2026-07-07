"""Validate the Nitro attestation verifier end to end on a synthetic document of the exact format:
a P-384 root CA -> leaf -> COSE_Sign1 (ES384) attestation doc. Accepts a valid doc; rejects a
tampered payload, a wrong root of trust, a stale nonce, and a wrong enclave measurement (PCR0).

The document format, signature scheme (ES384/COSE_Sign1), and chain logic are exactly AWS Nitro's;
swap in the real AWS_NitroEnclaves_Root-G1 root + a real enclave document to verify for real.
"""

import datetime
import sys
from pathlib import Path

import cbor2
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from veil.tee.verify import verify

_T0 = datetime.datetime(2023, 1, 1)
_T1 = datetime.datetime(2035, 1, 1)


def _cert(cn, issuer_cert=None, issuer_key=None):
    key = ec.generate_private_key(ec.SECP384R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    issuer = subject if issuer_cert is None else issuer_cert.subject
    b = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
         .public_key(key.public_key()).serial_number(x509.random_serial_number())
         .not_valid_before(_T0).not_valid_after(_T1))
    cert = b.sign(issuer_key or key, hashes.SHA384())
    return cert, key


def _sign_raw(key, data):
    r, s = decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA384())))
    return r.to_bytes(48, "big") + s.to_bytes(48, "big")


def _make_doc(pcr0=b"\x11" * 48, nonce=b"nonce-123"):
    root, root_key = _cert("AWS Nitro Root (synthetic)")
    leaf, leaf_key = _cert("enclave-leaf", issuer_cert=root, issuer_key=root_key)
    doc = {
        "module_id": "i-0abc-enc", "timestamp": 1_700_000_000, "digest": "SHA384",
        "pcrs": {0: pcr0}, "certificate": leaf.public_bytes(__import__("cryptography").hazmat.primitives.serialization.Encoding.DER),
        "cabundle": [root.public_bytes(__import__("cryptography").hazmat.primitives.serialization.Encoding.DER)],
        "public_key": None, "user_data": None, "nonce": nonce,
    }
    protected = cbor2.dumps({1: -35})
    payload = cbor2.dumps(doc)
    sig = _sign_raw(leaf_key, cbor2.dumps(["Signature1", protected, b"", payload]))
    cose = cbor2.dumps(cbor2.CBORTag(18, [protected, {}, payload, sig]))
    root_der = doc["cabundle"][0]
    return cose, root_der, pcr0, nonce


def test_verifier():
    cose, root_der, pcr0, nonce = _make_doc()

    got = verify(cose, root_der, expected_pcr0=pcr0, expected_nonce=nonce)   # valid
    assert got["module_id"] == "i-0abc-enc"

    # tampered payload (not re-signed) -> signature fails
    protected, unp, payload, sig = cbor2.loads(cose).value
    bad_doc = cbor2.loads(payload); bad_doc["module_id"] = "attacker"
    tampered = cbor2.dumps(cbor2.CBORTag(18, [protected, unp, cbor2.dumps(bad_doc), sig]))

    from cryptography import x509 as _x
    other_root, _ = _cert("some other root")
    other_root_der = other_root.public_bytes(__import__("cryptography").hazmat.primitives.serialization.Encoding.DER)

    rejects = [
        (tampered, root_der, pcr0, nonce),          # tampered doc
        (cose, other_root_der, pcr0, nonce),         # wrong root of trust
        (cose, root_der, pcr0, b"stale-nonce"),      # replay / stale
        (cose, root_der, b"\x99" * 48, nonce),       # wrong enclave measurement
    ]
    for args in rejects:
        try:
            verify(*[args[0], args[1]], expected_pcr0=args[2], expected_nonce=args[3])
            raise AssertionError("should have rejected")
        except Exception as e:
            assert not isinstance(e, AssertionError), "verifier accepted an invalid attestation"


if __name__ == "__main__":
    test_verifier()
    print("STAGE A: PASS — Nitro attestation verifier accepts valid docs, rejects tamper/wrong-root/replay/wrong-PCR.")
