from __future__ import annotations

import json

import numpy as np
import pytest

import db_schema
import indexer
import model_config
import project_config as pconfig


def test_iter_source_files_finds_supported_extensions(tmp_path, write_file):
    write_file(tmp_path, "a.py", "def foo(): pass\n")
    write_file(tmp_path, "b.js", "function bar() {}\n")
    write_file(tmp_path, "c.txt", "not code\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path)}
    assert found == {"a.py", "b.js"}


def test_iter_source_files_excludes_base_dir_names(tmp_path, write_file):
    write_file(tmp_path, "node_modules/pkg/index.js", "function foo() {}\n")
    write_file(tmp_path, ".venv/Lib/site-packages/thing.py", "def x(): pass\n")
    write_file(tmp_path, "real/app.py", "def y(): pass\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path)}
    assert found == {"app.py"}


def test_iter_source_files_extra_excluded_bare_name(tmp_path, write_file):
    write_file(tmp_path, "plugins/a.py", "def a(): pass\n")
    write_file(tmp_path, "app/b.py", "def b(): pass\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path, extra_excluded_dirs=frozenset({"plugins"}))}
    assert found == {"b.py"}


def test_iter_source_files_extra_excluded_path_prefix_is_scoped(tmp_path, write_file):
    # "engine/libraries/ck4" as a prefix must not exclude "webapp/libraries" - the whole
    # reason extra_excluded_dirs supports path-prefix entries, not just bare names (see
    # iter_source_files' own docstring: "libraries" isn't uniformly vendored-vs-first-party)
    write_file(tmp_path, "engine/libraries/ck4/vendor.js", "function v() {}\n")
    write_file(tmp_path, "webapp/libraries/real.py", "def real(): pass\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path, extra_excluded_dirs=frozenset({"engine/libraries/ck4"}))}
    assert found == {"real.py"}


def test_iter_source_files_forced_add_overrides_builtin_exclusion(tmp_path, write_file):
    # "target" is in EXCLUDED_DIR_NAMES (Cargo's build dir) - a project whose own first-party
    # code happens to live in a directory of that name needs a way to un-exclude it.
    write_file(tmp_path, "target/a.py", "def a(): pass\n")
    write_file(tmp_path, "app/b.py", "def b(): pass\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path, forced_add=frozenset({"target"}))}
    assert found == {"a.py", "b.py"}


def test_iter_source_files_ignores_folder_names_above_the_root(tmp_path, write_file):
    root = tmp_path / "build" / "proj"
    write_file(root, "a.py", "def a(): pass\n")
    write_file(root, "build/b.py", "def b(): pass\n")
    assert [p.name for p in indexer.iter_source_files(root)] == ["a.py"]


def test_iter_source_files_subtree_applies_project_relative_exclusions(tmp_path, write_file):
    write_file(tmp_path, "app/vendor/a.py", "def a(): pass\n")
    write_file(tmp_path, "app/b.py", "def b(): pass\n")
    found = indexer.iter_source_files(tmp_path / "app", frozenset({"app/vendor"}), project_root=tmp_path)
    assert [p.name for p in found] == ["b.py"]


def test_iter_source_files_excludes_minified_js(tmp_path, write_file):
    write_file(tmp_path, "lib.min.js", "function x(){}\n")
    write_file(tmp_path, "lib.js", "function y(){}\n")
    found = {p.name for p in indexer.iter_source_files(tmp_path)}
    assert found == {"lib.js"}


def test_iter_source_files_excludes_oversized_files(tmp_path):
    big = tmp_path / "big.py"
    big.write_text("x = 1\n" * 100_000)
    too_large = []
    assert list(indexer.iter_source_files(tmp_path, too_large=too_large)) == []
    assert too_large == [(big.stat().st_size, big)]
    assert list(indexer.iter_source_files(tmp_path, max_file_size_kb=1000)) == [big]


def test_file_hash_changes_with_content(tmp_path, write_file):
    p = write_file(tmp_path, "a.py", "def foo(): pass\n")
    h1 = indexer.file_hash(p)
    write_file(tmp_path, "a.py", "def foo(): return 1\n")
    h2 = indexer.file_hash(p)
    assert h1 != h2


def test_default_db_path_scopes_by_model():
    root = __import__("pathlib").Path("/proj")
    p1 = indexer.default_db_path(root, "intfloat/multilingual-e5-small")
    p2 = indexer.default_db_path(root, "BAAI/bge-m3")
    assert p1 != p2
    assert p1.name == "multilingual-e5-small.db"
    assert p2.name == "bge-m3.db"


def test_is_secrets_allowlisted_matches_project_root_relative_path(tmp_path, write_file):
    p = write_file(tmp_path, "app/cdr_processor.py", "x = 1\n")
    assert indexer._is_secrets_allowlisted(p, tmp_path, frozenset({"app/cdr_processor.py"}))


def test_is_secrets_allowlisted_false_for_unlisted_path(tmp_path, write_file):
    p = write_file(tmp_path, "app/other.py", "x = 1\n")
    assert not indexer._is_secrets_allowlisted(p, tmp_path, frozenset({"app/cdr_processor.py"}))


def test_is_secrets_allowlisted_false_when_outside_project_root(tmp_path):
    other_root = tmp_path / "sibling"
    other_root.mkdir()
    p = other_root / "cdr_processor.py"
    p.write_text("x = 1\n")
    assert not indexer._is_secrets_allowlisted(p, tmp_path / "proj", frozenset({"cdr_processor.py"}))


def test_default_db_path_data_dir_relocates_outside_root(tmp_path):
    root = tmp_path / "webapp"
    root.mkdir()
    default = indexer.default_db_path(root, "BAAI/bge-m3")
    relocated = indexer.default_db_path(root, "BAAI/bge-m3", data_dir="..")
    assert default == root / ".layergrep" / "bge-m3.db"
    assert relocated == tmp_path.resolve() / ".layergrep" / "bge-m3.db"


class _FakeModel:
    """Stands in for the real embedding model so index_project()'s bookkeeping can be tested
    without the "slow" marker, i.e. in CI too."""
    fail = False

    def encode(self, texts, **kwargs):
        if self.fail:
            raise RuntimeError("simulated CUDA out of memory")
        return np.ones((len(texts), model_config.get_embedding_dim(model_config.MODEL_NAME)), dtype=np.float32)


@pytest.fixture
def fake_model(monkeypatch):
    model = _FakeModel()
    monkeypatch.setitem(model_config._MODEL_CACHE, model_config.MODEL_NAME, model)
    return model


@pytest.fixture
def conn(tmp_path, fake_model):
    connection = db_schema.open_db(tmp_path / "index.db", model_config.MODEL_NAME, tmp_path)
    yield connection
    connection.close()


def _chunk_names(conn):
    return {row[0] for row in conn.execute("SELECT name FROM chunks")}


_CLEAN = "import helpers\n\ndef handler():\n    return 1\n"


@pytest.mark.parametrize(("broken", "stats_key"), [
    (b'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n', "secrets_skipped"),
    (b"def handler():\n    return '\xef'\n", "parse_errors"),
])
def test_file_reverted_after_being_skipped_is_indexed_again(tmp_path, write_file, conn, broken, stats_key):
    write_file(tmp_path, "helpers.py", "def helper():\n    pass\n")
    path = write_file(tmp_path, "main.py", _CLEAN)
    indexer.index_project(conn, tmp_path)

    path.write_bytes(broken)
    assert len(indexer.index_project(conn, tmp_path)[stats_key]) == 1
    assert _chunk_names(conn) == {"helper"}
    assert conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 0

    write_file(tmp_path, "main.py", _CLEAN)
    indexer.index_project(conn, tmp_path)
    assert _chunk_names(conn) == {"helper", "handler"}
    assert conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 1


def test_translations_reverted_after_being_skipped_are_indexed_again(tmp_path, write_file, conn):
    path = write_file(tmp_path, "ru.json", '{"greeting": "hello"}')
    indexer.index_json_translations(conn, path, tmp_path)
    write_file(tmp_path, "ru.json", '{"aws_key": "AKIAIOSFODNN7EXAMPLE"}')
    assert indexer.index_json_translations(conn, path, tmp_path)["secret_skipped"] is not None

    write_file(tmp_path, "ru.json", '{"greeting": "hello"}')
    assert indexer.index_json_translations(conn, path, tmp_path)["new_entries"] == 1


def test_index_project_rolls_back_when_embedding_fails(tmp_path, write_file, conn, fake_model):
    write_file(tmp_path, "main.py", "def old():\n    return 1\n")
    indexer.index_project(conn, tmp_path)

    write_file(tmp_path, "main.py", "def new():\n    return 1\n")
    fake_model.fail = True
    with pytest.raises(RuntimeError):
        indexer.index_project(conn, tmp_path)
    assert _chunk_names(conn) == {"old"}

    fake_model.fail = False
    assert indexer.index_project(conn, tmp_path)["changed_files"] == 1
    assert _chunk_names(conn) == {"new"}


def test_index_json_translations_rolls_back_when_embedding_fails(tmp_path, write_file, conn, fake_model):
    path = write_file(tmp_path, "ru.json", '{"old": "x"}')
    indexer.index_json_translations(conn, path, tmp_path)

    write_file(tmp_path, "ru.json", '{"new": "x"}')
    fake_model.fail = True
    with pytest.raises(RuntimeError):
        indexer.index_json_translations(conn, path, tmp_path)
    assert conn.execute("SELECT key_path FROM json_entries").fetchall() == [("old",)]

    fake_model.fail = False
    assert indexer.index_json_translations(conn, path, tmp_path)["changed"] is True
    assert conn.execute("SELECT key_path FROM json_entries").fetchall() == [("new",)]


def test_import_extraction_failure_keeps_chunks_and_the_rest_of_the_run(tmp_path, write_file, conn, monkeypatch):
    write_file(tmp_path, "bad.py", "def bad():\n    pass\n")
    write_file(tmp_path, "good.py", "import bad\n\ndef good():\n    pass\n")
    real_extract_imports = indexer.extract_imports

    def fake_extract_imports(path, project_root):
        if path.name == "bad.py":
            raise RecursionError("simulated")
        return real_extract_imports(path, project_root)

    monkeypatch.setattr(indexer, "extract_imports", fake_extract_imports)
    stats = indexer.index_project(conn, tmp_path)
    assert len(stats["parse_errors"]) == 1
    assert "bad.py" in stats["parse_errors"][0]
    assert _chunk_names(conn) == {"bad", "good"}
    assert conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 1


def test_indexing_a_subtree_keeps_the_rest_of_the_index(tmp_path, write_file, conn):
    write_file(tmp_path, "one/kept.py", "def kept():\n    pass\n")
    gone = write_file(tmp_path, "one/gone.py", "def gone():\n    pass\n")
    gone_in_subtree = write_file(tmp_path, "two/old.py", "def old():\n    pass\n")
    indexer.index_project(conn, tmp_path)

    gone.unlink()
    gone_in_subtree.unlink()
    write_file(tmp_path, "two/new.py", "def new():\n    pass\n")
    stats = indexer.index_project(conn, tmp_path / "two", project_root=tmp_path)
    assert stats["deleted_files"] == 2
    assert _chunk_names(conn) == {"kept", "new"}


@pytest.mark.slow
class TestIndexProjectRealModel:
    def _open(self, tmp_path):
        db_path = indexer.default_db_path(tmp_path, model_config.MODEL_NAME)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_schema.open_db(db_path, model_config.MODEL_NAME, tmp_path)

    def test_index_project_chunks_and_embeds(self, tmp_path, write_file):
        write_file(tmp_path, "app/main.py", "def handler():\n    return 1\n")
        conn = self._open(tmp_path)
        stats = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        assert stats["changed_files"] == 1
        assert stats["unchanged_files"] == 0
        assert stats["new_chunks"] == 1
        assert stats["parse_errors"] == []

        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        vector_count = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
        assert chunk_count == 1
        assert vector_count == 1

    def test_index_project_skips_unchanged_files_on_rerun(self, tmp_path, write_file):
        write_file(tmp_path, "app/main.py", "def handler():\n    return 1\n")
        conn = self._open(tmp_path)
        indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        stats2 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert stats2["changed_files"] == 0
        assert stats2["unchanged_files"] == 1
        assert stats2["new_chunks"] == 0

    def test_index_project_reindexes_changed_file(self, tmp_path, write_file):
        write_file(tmp_path, "app/main.py", "def handler():\n    return 1\n")
        conn = self._open(tmp_path)
        indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        write_file(tmp_path, "app/main.py", "def handler():\n    return 2\n\n\ndef other():\n    return 3\n")
        stats2 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert stats2["changed_files"] == 1
        assert stats2["new_chunks"] == 2

        names = {row[0] for row in conn.execute("SELECT name FROM chunks")}
        assert names == {"handler", "other"}

    def test_index_project_removes_chunks_for_deleted_file(self, tmp_path, write_file):
        p = write_file(tmp_path, "app/main.py", "def handler():\n    return 1\n")
        conn = self._open(tmp_path)
        stats1 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert stats1["new_chunks"] == 1

        p.unlink()
        stats2 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert stats2["deleted_files"] == 1
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 0

    def test_index_project_records_import_edges(self, tmp_path, write_file):
        write_file(tmp_path, "pkg/__init__.py", "")
        write_file(tmp_path, "pkg/helpers.py", "def foo():\n    pass\n")
        write_file(tmp_path, "main.py", "import pkg.helpers\n\ndef entry():\n    pass\n")
        conn = self._open(tmp_path)
        indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        rows = conn.execute("SELECT source_file, target_file FROM imports").fetchall()
        assert len(rows) == 1
        assert rows[0][1] == str(tmp_path / "pkg" / "helpers.py")

    def test_index_project_continues_after_parse_error(self, tmp_path, write_file, monkeypatch):
        # tree-sitter itself is error-tolerant (recovers via ERROR nodes rather than raising),
        # so a real parse failure has to be forced to exercise index_project's own
        # try/except-around-chunk_file path - what matters here is that one bad file doesn't
        # abort chunking of the rest (the exact bug process_class's None-body guard exists to
        # prevent, one level up: at the whole-file granularity instead of one class).
        write_file(tmp_path, "bad.py", "def broken(): pass\n")
        write_file(tmp_path, "good.py", "def good(): pass\n")

        real_chunk_file = indexer.chunk_file

        def fake_chunk_file(path):
            if path.name == "bad.py":
                raise RuntimeError("simulated parse failure")
            return real_chunk_file(path)

        monkeypatch.setattr(indexer, "chunk_file", fake_chunk_file)

        conn = self._open(tmp_path)
        stats = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        assert len(stats["parse_errors"]) == 1
        assert "bad.py" in stats["parse_errors"][0]
        names = {row[0] for row in conn.execute("SELECT name FROM chunks")}
        assert names == {"good"}

    def test_index_project_skips_file_containing_a_secret(self, tmp_path, write_file):
        write_file(tmp_path, "good.py", "def handler():\n    return 1\n")
        write_file(tmp_path, "bad.py", 'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n')
        conn = self._open(tmp_path)
        stats = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        assert len(stats["secrets_skipped"]) == 1
        assert "bad.py" in stats["secrets_skipped"][0]
        names = {row[0] for row in conn.execute("SELECT name FROM chunks")}
        assert names == {"handler"}
        known_paths = {row[0] for row in conn.execute("SELECT path FROM files")}
        assert str(tmp_path / "bad.py") not in known_paths
        assert str(tmp_path / "good.py") in known_paths

    def test_index_project_rescans_secret_file_every_run_until_fixed(self, tmp_path, write_file):
        write_file(tmp_path, "bad.py", 'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n')
        conn = self._open(tmp_path)
        stats1 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert len(stats1["secrets_skipped"]) == 1

        # no `files` row was ever written for it - a rerun with no changes at all must keep
        # re-scanning it (not silently drop it from both "changed" and "unchanged"), so the
        # moment the secret is removed it's picked back up automatically.
        stats2 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert len(stats2["secrets_skipped"]) == 1
        assert stats2["unchanged_files"] == 0

        write_file(tmp_path, "bad.py", "def handler():\n    return 1\n")
        stats3 = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
        assert stats3["secrets_skipped"] == []
        names = {row[0] for row in conn.execute("SELECT name FROM chunks")}
        assert names == {"handler"}

    def test_index_project_reports_oversized_files_and_follows_the_limit(self, tmp_path, write_file):
        def index(limit):
            write_file(tmp_path, ".layergrep.json", json.dumps({"max_file_size_kb": limit}))
            pconfig.reload_project_config(tmp_path)
            stats = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)
            return stats, {row[0] for row in conn.execute("SELECT name FROM chunks")}

        padding = "# padding\n" * 300
        write_file(tmp_path, "small.py", "def small():\n    return 1\n")
        write_file(tmp_path, "big.py", padding + "def big():\n    return 1\n")
        write_file(tmp_path, "bigger.py", padding * 2 + "def bigger():\n    return 1\n")
        conn = self._open(tmp_path)

        stats, names = index(1)
        assert [s.split(": ")[0] for s in stats["size_skipped"]] == [
            str(tmp_path / "bigger.py"), str(tmp_path / "big.py")]
        assert names == {"small"}

        stats, names = index(100)
        assert stats["size_skipped"] == []
        assert names == {"small", "big", "bigger"}

        stats, names = index(1)
        assert stats["deleted_files"] == 2
        assert names == {"small"}

    def test_index_project_allowlisted_secret_file_is_indexed_normally(self, tmp_path, write_file):
        # secrets_allowlist is the project-config escape hatch for a known false positive
        # (e.g. a comment whose example data coincidentally matches a credential's shape) -
        # the file must be indexed as if secrets_filter had never flagged it at all
        write_file(tmp_path, "bad.py", 'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n\ndef handler():\n    return 1\n')
        write_file(
            tmp_path, ".layergrep.json", json.dumps({"secrets_allowlist": ["bad.py"]})
        )
        conn = self._open(tmp_path)
        stats = indexer.index_project(conn, tmp_path, model_name=model_config.MODEL_NAME, project_root=tmp_path)

        assert stats["secrets_skipped"] == []
        names = {row[0] for row in conn.execute("SELECT name FROM chunks")}
        assert names == {"AWS_KEY", "handler"}
        known_paths = {row[0] for row in conn.execute("SELECT path FROM files")}
        assert str(tmp_path / "bad.py") in known_paths

    def test_index_json_translations_skips_file_containing_a_secret(self, tmp_path, write_file):
        write_file(tmp_path, "langs/ru.json", '{"aws_key": "AKIAIOSFODNN7EXAMPLE"}')
        conn = self._open(tmp_path)
        stats = indexer.index_json_translations(conn, tmp_path / "langs" / "ru.json", tmp_path,
                                                  model_name=model_config.MODEL_NAME)

        assert stats["secret_skipped"] is not None
        assert stats["new_entries"] == 0
        assert stats["new_chunks"] == 0
        assert conn.execute("SELECT COUNT(*) FROM json_entries").fetchone()[0] == 0

    def test_index_json_translations_allowlisted_secret_file_is_indexed_normally(self, tmp_path, write_file):
        write_file(tmp_path, "langs/ru.json", '{"aws_key": "AKIAIOSFODNN7EXAMPLE"}')
        write_file(tmp_path, ".layergrep.json", json.dumps({"secrets_allowlist": ["langs/ru.json"]}))
        conn = self._open(tmp_path)
        stats = indexer.index_json_translations(conn, tmp_path / "langs" / "ru.json", tmp_path,
                                                  model_name=model_config.MODEL_NAME)

        assert stats["secret_skipped"] is None
        assert stats["new_entries"] == 1
        entries = dict(conn.execute("SELECT key_path, value FROM json_entries").fetchall())
        assert entries == {"aws_key": "AKIAIOSFODNN7EXAMPLE"}

    def test_index_json_translations_creates_literal_and_vector_entries(self, tmp_path, write_file):
        write_file(tmp_path, "langs/ru.json", '{"greeting": "Привет", "farewell": "Пока"}')
        conn = self._open(tmp_path)
        stats = indexer.index_json_translations(conn, tmp_path / "langs" / "ru.json", tmp_path,
                                                  model_name=model_config.MODEL_NAME)
        assert stats["changed"] is True
        assert stats["new_entries"] == 2
        assert stats["new_chunks"] >= 1

        entries = dict(conn.execute("SELECT key_path, value FROM json_entries").fetchall())
        assert entries == {"greeting": "Привет", "farewell": "Пока"}

    def test_index_json_translations_skips_unchanged(self, tmp_path, write_file):
        write_file(tmp_path, "langs/ru.json", '{"a": "b"}')
        conn = self._open(tmp_path)
        indexer.index_json_translations(conn, tmp_path / "langs" / "ru.json", tmp_path,
                                         model_name=model_config.MODEL_NAME)
        stats2 = indexer.index_json_translations(conn, tmp_path / "langs" / "ru.json", tmp_path,
                                                   model_name=model_config.MODEL_NAME)
        assert stats2["changed"] is False
