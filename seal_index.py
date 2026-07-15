import argparse

from rag.artifact_integrity import (
    build_artifact_manifest,
    save_artifact_manifest,
    verify_artifact_manifest,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Create or preview the index artifact manifest.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the manifest preview without writing artifact_manifest.json.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    manifest = build_artifact_manifest() if args.dry_run else save_artifact_manifest()
    verification = {"verified": "not_written"} if args.dry_run else verify_artifact_manifest()

    print("Index Artifact Manifest")
    print("=" * 40)
    print(f"dry_run: {args.dry_run}")
    print(f"manifest_version: {manifest['manifest_version']}")
    print(f"created_at: {manifest['created_at']}")
    print(f"files: {len(manifest['files'])}")
    print(f"verified: {verification['verified']}")

    for file_record in manifest["files"]:
        print(f"- {file_record['path']} ({file_record['size_bytes']} bytes)")

    if not args.dry_run and not verification["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
