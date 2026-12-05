import json

from harness import cachepaths as C
from harness import pricing
from harness.run import load_cache_for


def _rec(key, **kw):
    return json.dumps({"key": key, "model": "gpt-4.1-mini",
                       "usage": {"input_tokens": 1000, "output_tokens": 100, "n_calls": 1}, **kw})


def test_cache_path_is_per_task_folder(tmp_path):
    p = C.cache_path("banking77", "p_true", "deepinfra/Qwen3", tmp_path)
    assert p == tmp_path / "banking77" / "banking77__p_true__deepinfra-Qwen3.jsonl"
    assert C.legacy_cache_path("banking77", "p_true", "deepinfra/Qwen3", tmp_path).parent == tmp_path


def test_read_paths_falls_back_to_flat_and_prefers_new(tmp_path):
    assert C.read_paths("t", "m", "x", tmp_path) == []
    flat = C.legacy_cache_path("t", "m", "x", tmp_path)
    flat.write_text("{}\n", encoding="utf-8")
    assert C.read_paths("t", "m", "x", tmp_path) == [flat]
    new = C.cache_path("t", "m", "x", tmp_path)
    new.parent.mkdir()
    new.write_text("{}\n", encoding="utf-8")
    assert C.read_paths("t", "m", "x", tmp_path) == [flat, new]  # new read last, so it wins


def test_load_cache_for_merges_flat_then_new(tmp_path, monkeypatch):
    import harness.run as R
    monkeypatch.setattr(R, "CACHE_DIR", tmp_path)
    C.legacy_cache_path("t", "m", "x", tmp_path).write_text(_rec("a", v=1) + "\n" + _rec("b", v=1) + "\n", encoding="utf-8")
    new = C.cache_path("t", "m", "x", tmp_path)
    new.parent.mkdir()
    new.write_text(_rec("b", v=2) + "\n", encoding="utf-8")
    got = load_cache_for("t", "m", "x")
    assert set(got) == {"a", "b"} and got["b"]["v"] == 2


def test_iter_cache_files_and_spend_see_both_layouts_but_not_exec(tmp_path):
    (tmp_path / "t1").mkdir()
    (tmp_path / "t1" / "t1__m__x.jsonl").write_text(_rec("a") + "\n", encoding="utf-8")
    (tmp_path / "t2__m__x.jsonl").write_text(_rec("b") + "\n", encoding="utf-8")  # stray flat file
    (tmp_path / "t2_exec").mkdir()
    (tmp_path / "t2_exec" / "exec.jsonl").write_text("torn{", encoding="utf-8")  # would break json.loads
    names = [p.name for p in C.iter_cache_files(tmp_path)]
    assert names == ["t1__m__x.jsonl", "t2__m__x.jsonl"]
    assert [p.name for p in C.iter_cache_files(tmp_path, task="t2")] == ["t2__m__x.jsonl"]
    assert pricing.cache_spend(tmp_path)["gpt-4.1-mini"]["calls"] == 2


def test_name_in_both_places_counted_once(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "t__m__x.jsonl").write_text(_rec("a") + "\n", encoding="utf-8")
    (tmp_path / "t__m__x.jsonl").write_text(_rec("a") + "\n", encoding="utf-8")
    files = C.iter_cache_files(tmp_path)
    assert len(files) == 1 and files[0].parent.name == "t"
