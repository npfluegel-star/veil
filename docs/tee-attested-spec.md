# Spec: TEE-attested confidential inference (needs cloud hardware to run)

**Goal.** Close the gap software attestation cannot: prove the server *executed* the committed model,
not just that it *claims* to. Hardware TEEs (AWS Nitro Enclaves, Intel SGX, AMD SEV-SNP) produce an
attestation rooted in the CPU that is unforgeable. Combine that execution-integrity with FHE data
privacy → **private inference you can also verify ran correctly, deployably** — the real answer to
the limit in [`attestation.md`](attestation.md). This is genuinely novel and genuinely hard.

## Architecture (AWS Nitro Enclaves path)

```
client  ──(1) request attestation (nonce) ──▶  host  ──▶  enclave (Nitro)
        ◀─(2) attestation document ──────────         (measures: enclave image + server.zip hash)
   verify doc vs AWS Nitro root cert; check PCRs == committed measurement; check nonce
        ──(3) encrypted input (FHE) ─────────▶  host  ──▶  enclave: FHEModelServer.run on ciphertext
        ◀─(4) encrypted result ──────────────
   decrypt locally
```

- **Enclave** (runs `veil serve` inside a Nitro enclave image): loads `server.zip`; the enclave image
  + the `server.zip` hash are covered by the enclave measurement (PCRs). On request it calls the Nitro
  Security Module to produce an **attestation document** (COSE_Sign1/CBOR, signed by AWS's Nitro
  hardware root) embedding the PCRs, a client nonce, and the committed `server_sha256`.
- **Client** verifies: the document's cert chain to the **AWS Nitro root cert**; the signature; the
  PCRs match the model author's published enclave/model measurement; the nonce is fresh. Only then
  does it send FHE-encrypted input. Now the client knows: genuine enclave + committed code/model +
  its data stays encrypted throughout.

## Build plan

- `veil/tee/verify.py` — the client-side attestation-document verifier (COSE/CBOR + X.509 chain to
  the AWS Nitro root). **Buildable + testable now** against AWS's published root + sample documents;
  this is the real crypto and the hard part client-side.
- `veil/tee/enclave.py` + Dockerfile.eif — the enclave-side server + NSM attestation call. **Requires
  a Nitro-enabled EC2 instance to build (`.eif`) and run.**
- `veil/tee/host.py` — the parent-instance relay (vsock ↔ HTTP).
- Extend `VeilClient(url, expected_pcrs=…, nonce=…)` to require + verify the attestation.

## What I need from you to run it for real

An AWS account with **Nitro Enclaves**: a nitro-enabled EC2 instance (e.g. `m5.xlarge`+), the Nitro
CLI, and enclave allocation. (Azure confidential VMs / SGX are alternative backends behind the same
`verify` interface.) Until then I can build + unit-test the client-side verifier against AWS sample
vectors; the enclave run needs the hardware.

## Honesty

This is real hardware-rooted trust — **not** a software simulation (a simulated TEE would carry no
more trust than the Ed25519 attestation already shipped, so we won't pretend). It's the deployable
path to verifiable-confidential inference while full verifiable-FHE remains open research.
