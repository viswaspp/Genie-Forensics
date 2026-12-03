"""Run ONLY inside the separately validated legacy SteganoGAN environment.
Receives JSON job path; generates a PNG and verifies exact message recovery.
"""
import json
import sys
from steganogan import SteganoGAN

job = json.load(open(sys.argv[1]))
model = SteganoGAN.load(architecture=job["architecture"])
if not job.get("verify_only", False):
    model.encode(job["cover"], job["output"], job["message"])
recovered = model.decode(job["output"])
if recovered != job["message"]:
    raise RuntimeError("Payload round-trip verification failed")
print(json.dumps({"round_trip_verified": True}))
