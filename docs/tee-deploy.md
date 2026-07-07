# Deploying verifiable-confidential inference on AWS Nitro Enclaves

This runs the full thing for real: **privacy** (FHE — the enclave never sees plaintext) **+ proven
execution** (the client verifies, via AWS's hardware root of trust, that a genuine enclave running the
committed code + model handled its request). This is the deployable answer to the software-attestation
limit. The stack (`veil/tee/*`) is built and its plumbing is tested locally; these steps run it on real
hardware.

## Prereqs

A Nitro-enabled EC2 instance (e.g. `m5.xlarge`, "Enclave" enabled), with `docker` and `nitro-cli`
installed, and the Nitro allocator running.

## 1. Bundle the model

```bash
veil package logistic_regression breast_cancer ./deploy       # -> ./deploy/{client.zip,server.zip}
```

## 2. Build the enclave image (`.eif`) — this measures code + model into PCR0

```bash
docker build -f Dockerfile.enclave -t veil-enclave .
nitro-cli build-enclave --docker-uri veil-enclave --output-file veil.eif
# ^ prints PCR0/PCR1/PCR2. PUBLISH PCR0 — it's the measurement clients pin.
```

## 3. Run the enclave + the host relay

```bash
nitro-cli run-enclave --eif-path veil.eif --cpu-count 2 --memory 3000 --enclave-cid 16
veil tee-host ./deploy --enclave-cid 16 --http-port 8000       # parent instance, untrusted relay
```

## 4. Client: attested private inference

Get the AWS Nitro root cert (published once, out of band):
```bash
curl -sO https://aws-nitro-enclaves.amazonaws.com/AWS_NitroEnclaves_Root-G1.zip && unzip -p AWS_NitroEnclaves_Root-G1.zip > aws_root.pem
```
```python
import hashlib
from cryptography import x509
from veil.client import VeilClient

aws_root_der = x509.load_pem_x509_certificate(open("aws_root.pem","rb").read()).public_bytes(
    __import__("cryptography").hazmat.primitives.serialization.Encoding.DER)
server_hash = hashlib.sha256(open("deploy/server.zip","rb").read()).digest()

c = VeilClient(
    "http://<instance>:8000",
    aws_root_der=aws_root_der,
    expected_pcr0=bytes.fromhex("<PCR0 from step 2>"),
    expected_server_sha256=server_hash,
)
c.predict_label(x)     # verified genuine enclave + committed model; your input stays encrypted
```

If the enclave isn't genuine, isn't running the committed image (PCR0), serves a different model
(`user_data`), or the attestation is stale (nonce) — `VeilClient` raises **before** sending anything.

## What's proven vs. not

Proven now (hardware root of trust): the response came from a **genuine Nitro enclave** running the
**exact committed code + model**, and the client's data stayed **encrypted** throughout (FHE). This is
real verifiable-confidential inference for the trust model "trust the AWS hardware root + the published
measurement." Full cryptographic proof of the FHE *computation itself* (no hardware trust at all) is
verifiable FHE — still open research. This is the deployable path there.
