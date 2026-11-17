import importlib.util
from pathlib import Path
import pytest


@pytest.fixture
def migration():
    source = Path(__file__).resolve().parents[2] / "tools/import_adasprint_kernels.py"
    spec = importlib.util.spec_from_file_location("source_import_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_source(module, root):
    root.mkdir()
    (root / "a.cu").write_bytes(b"// a\n")
    (root / "b.cu").write_bytes(b"// b\n")
    module.SOURCES = {name: (name, module.git_blob_sha((root / name).read_bytes()))
                      for name in ("a.cu", "b.cu")}


def test_migration_preserves_bytes_and_is_idempotent(migration, tmp_path):
    src, dst = tmp_path / "source", tmp_path / "destination"
    fixture_source(migration, src)
    a = migration.migrate(src, dst)
    b = migration.migrate(src, dst)
    assert a == b
    assert (src / "a.cu").read_bytes() == (dst / "a.cu").read_bytes()


def test_migration_rejects_changed_source_before_writing(migration, tmp_path):
    src, dst = tmp_path / "source", tmp_path / "destination"
    fixture_source(migration, src)
    (src / "b.cu").write_text("changed")
    with pytest.raises(RuntimeError, match="reviewed blob"):
        migration.migrate(src, dst)
    assert not dst.exists()


def test_migration_preserves_conflicting_destination(migration, tmp_path):
    src, dst = tmp_path / "source", tmp_path / "destination"
    fixture_source(migration, src)
    dst.mkdir()
    (dst / "b.cu").write_text("local work")
    with pytest.raises(FileExistsError):
        migration.migrate(src, dst)
    assert not (dst / "a.cu").exists()
    assert (dst / "b.cu").read_text() == "local work"
