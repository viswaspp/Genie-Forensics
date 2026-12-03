"""Request and verify RFC 3161 token with locally provisioned OpenSSL and trust roots.
Operator supplies trusted TSA configuration; no arbitrary URL is accepted by the API.
The TSA's signature algorithm is not assumed to be post-quantum secure.
"""
import argparse
import subprocess
from pathlib import Path
from urllib.parse import urlparse
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", required=True)
parser.add_argument("--tsa-url", required=True)
parser.add_argument("--ca-file", required=True)
parser.add_argument("--tsa-chain", required=True)
args = parser.parse_args()
if urlparse(args.tsa_url).scheme != "https":
    raise ValueError("TSA URL must use HTTPS")
root = Path(args.bundle)
manifest = root / "manifest.json"
query, reply = root / "timestamp.tsq", root / "timestamp.tsr"
if query.exists() or reply.exists():
    raise ValueError("Timestamp artifacts already exist; preserve them instead of overwriting")
subprocess.run(["openssl", "ts", "-query", "-data", str(manifest), "-sha256", "-cert", "-out", str(query)], check=True, timeout=30)
with requests.post(args.tsa_url, data=query.read_bytes(),
                   headers={"Content-Type": "application/timestamp-query"},
                   timeout=(10, 30), allow_redirects=False, stream=True) as response:
    if response.status_code != 200:
        raise RuntimeError("TSA returned non-success status")
    content = bytearray()
    for chunk in response.iter_content(65536):
        content.extend(chunk)
        if len(content) > 2 * 1024 * 1024:
            raise ValueError("TSA response exceeds limit")
reply.write_bytes(content)
subprocess.run(["openssl", "ts", "-verify", "-queryfile", str(query), "-in", str(reply),
                "-CAfile", args.ca_file, "-untrusted", args.tsa_chain], check=True, timeout=30)
subprocess.run(["openssl", "ts", "-verify", "-data", str(manifest), "-in", str(reply),
                "-CAfile", args.ca_file, "-untrusted", args.tsa_chain], check=True, timeout=30)
print("Timestamp verified against query, manifest bytes, and supplied trust store; no PQC TSA claim.")
