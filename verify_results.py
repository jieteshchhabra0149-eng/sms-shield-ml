"""Offline aggregate-only reproduction check; never reads the source SMS archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

FROZEN_SHA256 = "8503783dd61a6e7591e4ba4fe68420d88df414b7e7e57487d999bd81013fc6e7"
MAX_REPORT_BYTES = 65536
ABS_TOLERANCE = 1e-9


class VerificationError(Exception):
    """Only safe, fixed diagnostic messages or trusted schema paths."""


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VerificationError("Duplicate report field")
        result[key] = value
    return result


def reject_constant(_):
    raise VerificationError("Non-finite report value")


def read_report(path: Path, expected_hash=None):
    try:
        with path.open("rb") as f:
            data = f.read(MAX_REPORT_BYTES + 1)
    except OSError:
        raise VerificationError("Cannot read report") from None
    if len(data) > MAX_REPORT_BYTES:
        raise VerificationError("Report exceeds aggregate size limit")
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise VerificationError("Frozen report checksum mismatch")
    try:
        return json.loads(data, object_pairs_hook=reject_duplicates,
                          parse_constant=reject_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise VerificationError("Invalid aggregate JSON") from None


def compare(reference, candidate, path="results"):
    """Exact trusted schema, counts and metadata; tiny absolute float tolerance."""
    if type(reference) is dict:
        if type(candidate) is not dict or reference.keys() != candidate.keys():
            raise VerificationError(f"Aggregate schema mismatch at {path}")
        for key in reference:
            # Only the integrity-checked reference's keys enter output messages.
            compare(reference[key], candidate[key], f"{path}.{key}")
    elif type(reference) is float:
        if type(candidate) not in (float, int):
            raise VerificationError(f"Metric type mismatch at {path}")
        try:
            matches = 0 <= candidate <= 1 and math.isfinite(candidate) and math.isclose(
                reference, candidate, rel_tol=0, abs_tol=ABS_TOLERANCE
            )
        except OverflowError:
            matches = False
        if not matches:
            raise VerificationError(f"Metric mismatch at {path}")
    elif type(candidate) is not type(reference) or candidate != reference:
        raise VerificationError(f"Metadata/count mismatch at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", type=Path,
                        help="Fresh aggregate JSON; omit to check shipped frozen report only")
    args = parser.parse_args()
    try:
        reference = read_report(Path(__file__).with_name("results.json"), FROZEN_SHA256)
        if args.candidate is None:
            print("Frozen report integrity: OK")
        else:
            candidate = read_report(args.candidate)
            compare(reference, candidate)
            print("Frozen report integrity and aggregate reproduction match: OK")
        return 0
    except VerificationError as exc:
        # Never print candidate field names, raw data, paths or arbitrary exception text.
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
