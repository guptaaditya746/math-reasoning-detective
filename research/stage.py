"""Stage a small, approved aggregate CSV from an explicit path or HTTPS URL."""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from replay import read_scores

LIMIT = 5 * 1024 * 1024


class DirectOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--allow-https", action="store_true")
    args = parser.parse_args()
    if args.source.startswith("https://"):
        if not args.allow_https:
            parser.error("Remote input requires --allow-https")
        source = urllib.request.build_opener(DirectOnly()).open(args.source, timeout=20)
    else:
        source = Path(args.source).open("rb")
    with source:
        payload = source.read(LIMIT + 1)
    if len(payload) > LIMIT:
        parser.error("Only aggregate tables up to 5 MiB are supported")
    if hashlib.sha256(payload).hexdigest() != args.sha256.lower():
        parser.error("Digest mismatch")
    with tempfile.TemporaryDirectory() as folder:
        temporary = Path(folder) / "scores.csv"
        temporary.write_bytes(payload)
        read_scores(temporary)
        with temporary.open("rb") as verified, args.destination.open("xb") as output:
            shutil.copyfileobj(verified, output)


if __name__ == "__main__":
    main()
