"""Checks that the webpage builds from the saved results and has no gaps or broken images."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from build_site import FIGURES, build, pct, pp  # noqa: E402
from config import OUTPUT_DIR, ROOT  # noqa: E402


def _body_text(html):
    """Visible text of the page body, without the CSS block."""
    body = html.split("<body>", 1)[1]
    return re.sub(r"<[^>]+>", " ", body)


def test_page_builds_without_placeholders(tmp_path):
    html = build(tmp_path).read_text()
    text = _body_text(html)
    for bad in ["{", "}", "nan", "None", "NaN", "inf%"]:
        assert bad not in text, f"found {bad!r} in page text"


def test_every_image_exists_and_is_used(tmp_path):
    html = build(tmp_path).read_text()
    srcs = re.findall(r'<img src="([^"]+)"', html)
    assert sorted(Path(s).name for s in srcs) == sorted(FIGURES)
    for s in srcs:
        assert (tmp_path / s).is_file()


def test_headline_numbers_match_the_results_file(tmp_path):
    html = build(tmp_path).read_text()
    t = json.loads((OUTPUT_DIR / "final" / "test_results.json").read_text())
    gap = t["paired_cnn_minus_svm_hog_color"]["cnn_mean_of_seeds"]
    best_svm = next(m for m in t["models"] if m["model"] == "svm_hog_color")
    assert pct(t["cnn_main_test_acc_mean"]) in html
    assert pct(best_svm["test_acc"]) in html
    assert pp(gap["diff"]) in html


def test_non_ai_numbers_match_their_sources(tmp_path):
    html = build(tmp_path).read_text()
    rules = json.loads((OUTPUT_DIR / "final" / "rule_baseline_test.json").read_text())
    human = json.loads((ROOT / "data" / "human_benchmarks.json").read_text())
    assert 'id="q1"' in html and 'id="q4"' in html
    assert pct(rules["acc"]) in html
    assert f"{human['ho_phuoc_2018']['accuracy_pct']:.1f}%" in html
    assert "arxiv.org/abs/1811.07270" in html and "arxiv.org/abs/1908.07086" in html
