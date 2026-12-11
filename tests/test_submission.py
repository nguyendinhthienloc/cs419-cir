import csv
import json

import pytest

from cir.data import Query
from cir.submission import read_submission, validate_submission, write_submission

P = "cirr:img:"
QUERIES = [Query("cirr:val:q:1", "make it red", [P + "ref1"]),
           Query("cirr:val:q:2", "two dogs", [P + "ref2", P + "ref3"])]
CORPUS = [P + n for n in ["ref1", "ref2", "ref3"] + [f"i{j}" for j in range(60)]]


def _write_rows(path, rows, header=("query_index", "retrieved_image_id")):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_csv_roundtrip_and_valid(tmp_path):
    ranked = {"cirr:val:q:1": [P + "i1", P + "i2", P + "i1"], "cirr:val:q:2": [P + f"i{j}" for j in range(60)]}
    path = write_submission(ranked, tmp_path / "sub.csv", fmt="csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "query_index,retrieved_image_id"
    assert lines[1] == f"cirr:val:q:1,{P}i1"
    back = read_submission(path)
    assert back["cirr:val:q:1"] == [P + "i1", P + "i2"]          # duplicate dropped, order kept
    assert len(back["cirr:val:q:2"]) == 50                        # truncated to k
    assert validate_submission(path, QUERIES, CORPUS) == []


def test_write_rejects_bad_k(tmp_path):
    with pytest.raises(ValueError):
        write_submission({"q": ["a"]}, tmp_path / "s.csv", k=51)
    with pytest.raises(ValueError):
        write_submission({"q": ["a"]}, tmp_path / "s.csv", fmt="xml")


def test_validator_catches_duplicates_reference_and_k(tmp_path):
    path = tmp_path / "bad.csv"
    rows = [("cirr:val:q:1", P + "i1"), ("cirr:val:q:1", P + "i1"),             # duplicate
            ("cirr:val:q:1", P + "ref1")]                                          # its reference
    rows += [("cirr:val:q:2", P + f"i{j}") for j in range(51)]                     # K = 51
    _write_rows(path, rows)
    problems = validate_submission(path, QUERIES, CORPUS)
    text = "\n".join(problems)
    assert "duplicate" in text
    assert "reference" in text and "ref1" in text
    assert "K=51" in text


def test_validator_catches_missing_unknown_and_bad_ids(tmp_path):
    path = tmp_path / "bad.csv"
    _write_rows(path, [("cirr:val:q:1", P + "nope"), ("cirr:val:q:9", P + "i1")])
    text = "\n".join(validate_submission(path, QUERIES, CORPUS))
    assert "1 queries missing" in text and "cirr:val:q:2" in text
    assert "unknown queries" in text
    assert "not in corpus" in text


def test_validator_second_reference_and_header(tmp_path):
    path = tmp_path / "ref2.csv"
    _write_rows(path, [("cirr:val:q:1", P + "i1"), ("cirr:val:q:2", P + "ref3")])
    assert any("ref3" in p for p in validate_submission(path, QUERIES, CORPUS))
    bad = tmp_path / "hdr.csv"
    _write_rows(bad, [("cirr:val:q:1", P + "i1")], header=("qid", "img"))
    assert "bad header" in validate_submission(bad, QUERIES, CORPUS)[0]
    assert validate_submission(tmp_path / "none.csv", QUERIES, CORPUS)


def test_cirr_json(tmp_path):
    ranked = {"cirr:val:q:1": [P + "i1", P + "i2"], "cirr:val:q:2": [P + "i3"]}
    path = write_submission(ranked, tmp_path / "sub.json", fmt="cirr_json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"version": "rc2", "metric": "recall", "1": ["i1", "i2"], "2": ["i3"]}
    assert validate_submission(path, QUERIES, CORPUS) == []
    data["1"] = ["ref1", "i1"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert any("reference" in p for p in validate_submission(path, QUERIES, CORPUS))


def test_validator_catches_malformed_csv_rows(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("query_index,retrieved_image_id\n"
                    f"cirr:val:q:1,{P}i1\n"
                    "\n"                                   # blank line
                    f"cirr:val:q:2,{P}i2,extra\n"          # 3 columns
                    f"cirr:val:q:2,{P}i3\n", encoding="utf-8")
    problems = validate_submission(path, QUERIES, CORPUS)
    assert any("2 malformed csv rows" in p for p in problems)


def test_validator_json_types_and_suffix_case(tmp_path):
    path = tmp_path / "sub.JSON"
    path.write_text(json.dumps({"version": "rc2", "metric": "recall", "1": "i1", "2": ["i3"]}), encoding="utf-8")
    text = "\n".join(validate_submission(path, QUERIES, CORPUS))
    assert "not lists of strings" in text
    path.write_text(json.dumps(["i1"]), encoding="utf-8")
    assert validate_submission(path, QUERIES, CORPUS) == ["cirr_json must be a json object"]


def test_codabench_format_roundtrip(tmp_path):
    import json, zipfile
    from cir.data import Query
    from cir.submission import validate_submission, write_submission, read_submission
    qs = [Query("q1", "t", ["cirr:img:r1"]), Query("q2", "t", ["cirr:img:r2"])]
    corpus = ["cirr:img:a", "cirr:img:b", "cirr:img:r1", "cirr:img:r2"]
    p = write_submission({"q1": ["cirr:img:a", "cirr:img:b", "cirr:img:a"], "q2": ["cirr:img:b"]}, tmp_path / "submission.csv")
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "input_id,image_ids"
    assert json.loads(next(__import__("csv").reader([lines[1]]))[1]) == ["cirr:img:a", "cirr:img:b"]
    assert read_submission(p) == {"q1": ["cirr:img:a", "cirr:img:b"], "q2": ["cirr:img:b"]}
    assert validate_submission(p, qs, corpus) == []
    assert zipfile.ZipFile(tmp_path / "submission.zip").namelist() == ["submission.csv"]
