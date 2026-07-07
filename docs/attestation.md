# Model-integrity attestation

FHE hides your **data** from the server. It says nothing about the reverse question: *is the server
running the model it claims, or a swapped / backdoored circuit on my ciphertext?* Today a private-
inference client just trusts the server. `veil attest` closes part of that gap.

## How it works

```bash
veil package logistic_regression breast_cancer ./deploy
veil attest ./deploy --author alice --model logreg-v1
#   signed manifest -> ./deploy/manifest.json
#   author pubkey (give this to clients): 3f9a...   <- publish this
veil serve ./deploy
```

The author signs a manifest committing to `sha256(client.zip)` and `sha256(server.zip)` with an
Ed25519 key. The client verifies it before trusting the endpoint:

```python
from veil.client import VeilClient
c = VeilClient("http://host:8000", author_pubkey="3f9a...")   # refuses to run if verification fails
c.predict_label(x)
```

`VeilClient` fetches the server's `/manifest`, checks it's signed by the expected author, and checks
that the `client.zip` it received matches the signed commitment. `c.manifest` exposes the committed
`server_sha256` so you can also check it against a published model card.

## What this guarantees — and what it does not (read this)

**Guaranteed (cryptographic):**
- The client encrypts under the author's **committed** `client.zip` — so quantization, crypto params,
  and the I/O spec cannot be silently swapped.
- The manifest (including the committed `server.zip` hash) is **authentically the author's** (signed).

**Not guaranteed:**
- That the server actually **executed** that `server.zip` on your ciphertext. A malicious server
  could serve the correct manifest but run a different, key-compatible circuit. Proving the
  *execution* itself is **verifiable FHE** — an open research problem.

So attestation is **trust-minimized + transparent** (certificate-transparency style), not zero-trust.
It raises the bar meaningfully — param tampering and model-card lies become detectable — without
overclaiming a guarantee the cryptography does not yet provide. Full verifiable-confidential inference
(privacy **and** proven-correct execution) is the frontier this points at.
