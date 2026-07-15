import hashlib
from pathlib import Path

from rag.config import (
    BM25_INDEX_PATH,
    FAISS_INDEX_PATH,
    INDEX_ARTIFACT_MANIFEST_PATH,
    INDEX_ARTIFACT_MANIFEST_VERSION,
    INDEX_METADATA_PATH,
)
from rag.index_metadata import load_json, save_json, utc_now_iso


def sha256_file(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def project_relative_path(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def index_artifact_paths(index_path=FAISS_INDEX_PATH):
    index_path = Path(index_path)
    return [
        index_path / "index.faiss",
        index_path / "index.pkl",
        Path(BM25_INDEX_PATH),
        Path(INDEX_METADATA_PATH),
    ]


def build_artifact_manifest(index_path=FAISS_INDEX_PATH):
    files = []
    missing_files = []

    for artifact_path in index_artifact_paths(index_path):
        if not artifact_path.exists():
            missing_files.append(project_relative_path(artifact_path))
            continue

        files.append(
            {
                "path": project_relative_path(artifact_path),
                "size_bytes": artifact_path.stat().st_size,
                "sha256": sha256_file(artifact_path),
            }
        )

    if missing_files:
        raise FileNotFoundError(
            "Cannot seal index artifacts because required files are missing: "
            + ", ".join(missing_files)
        )

    return {
        "manifest_version": INDEX_ARTIFACT_MANIFEST_VERSION,
        "created_at": utc_now_iso(),
        "hash_algorithm": "sha256",
        "files": files,
    }


def save_artifact_manifest(
    index_path=FAISS_INDEX_PATH,
    manifest_path=INDEX_ARTIFACT_MANIFEST_PATH,
):
    manifest = build_artifact_manifest(index_path)
    save_json(manifest, manifest_path)
    return manifest


def verify_artifact_manifest(manifest_path=INDEX_ARTIFACT_MANIFEST_PATH):
    manifest = load_json(manifest_path)
    if not manifest:
        return {
            "manifest_present": False,
            "verified": False,
            "missing_files": [],
            "changed_files": [],
            "manifest_path": manifest_path,
        }

    missing_files = []
    changed_files = []

    for file_record in manifest.get("files", []):
        artifact_path = Path(file_record["path"])
        if not artifact_path.exists():
            missing_files.append(file_record["path"])
            continue

        current_hash = sha256_file(artifact_path)
        current_size = artifact_path.stat().st_size
        if (
            current_hash != file_record.get("sha256")
            or current_size != file_record.get("size_bytes")
        ):
            changed_files.append(
                {
                    "path": file_record["path"],
                    "expected_sha256": file_record.get("sha256"),
                    "current_sha256": current_hash,
                    "expected_size_bytes": file_record.get("size_bytes"),
                    "current_size_bytes": current_size,
                }
            )

    return {
        "manifest_present": True,
        "verified": not missing_files and not changed_files,
        "missing_files": missing_files,
        "changed_files": changed_files,
        "manifest_path": manifest_path,
        "manifest_version": manifest.get("manifest_version"),
        "created_at": manifest.get("created_at"),
        "file_count": len(manifest.get("files", [])),
    }


def assert_artifacts_verified(manifest_path=INDEX_ARTIFACT_MANIFEST_PATH):
    result = verify_artifact_manifest(manifest_path)

    if not result["manifest_present"]:
        raise FileNotFoundError(
            "Index artifact manifest is missing. Run `python .\\seal_index.py` "
            "or rebuild with `python .\\index_documents.py`."
        )

    if not result["verified"]:
        details = []
        if result["missing_files"]:
            details.append("missing files: " + ", ".join(result["missing_files"]))
        if result["changed_files"]:
            changed_paths = [
                changed_file["path"]
                for changed_file in result["changed_files"]
            ]
            details.append("changed files: " + ", ".join(changed_paths))

        raise RuntimeError(
            "Index artifact integrity verification failed. "
            + "; ".join(details)
            + ". Rebuild the index with `python .\\index_documents.py`."
        )

    return result
