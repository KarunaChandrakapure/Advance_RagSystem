from rag.artifact_integrity import save_artifact_manifest, verify_artifact_manifest


def main():
    manifest = save_artifact_manifest()
    verification = verify_artifact_manifest()

    print("Index Artifact Manifest")
    print("=" * 40)
    print(f"manifest_version: {manifest['manifest_version']}")
    print(f"created_at: {manifest['created_at']}")
    print(f"files: {len(manifest['files'])}")
    print(f"verified: {verification['verified']}")

    for file_record in manifest["files"]:
        print(f"- {file_record['path']} ({file_record['size_bytes']} bytes)")

    if not verification["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
