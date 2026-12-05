"""Operator CLI:  python -m hcgrag.cli ingest [tenant ...]   |   python -m hcgrag.cli status"""
import json
import sys

from .runtime import Runtime


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    rt = Runtime()
    if cmd == "ingest":
        for t in sys.argv[2:] or ["hospital_A", "hospital_B"]:
            rt.blob  # noqa: B018 - ensure stores are initialised
            from .ingestion.pipeline import seed_blobs_from_corpus
            seed_blobs_from_corpus(rt.blob, rt.settings.corpus_dir, t)
            _, rep = rt.ingest(t)
            print(json.dumps({k: v for k, v in rep.items() if k not in ("quarantined",)}))
            print(f"  quarantined/redacted items: {len(rep['quarantined'])}")
    else:
        print(json.dumps({"tenants": rt.tenants(), "embedder": rt.embedder.name, "cache": rt.cache.backend}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
