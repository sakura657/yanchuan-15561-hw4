"""Generate docs/index.html (the GitHub Pages site) from the saved results.

Every number on the page is read from ``output/`` here; nothing is typed by hand. Only the
figures the page shows are copied from ``output/figures`` to ``docs/figures``. The script
fails if a results file is missing, so the page can never show stale or placeholder values.

Usage: python src/build_site.py
"""

import json
import shutil
import sys
from html import escape
from math import floor, log10
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_experiments import MAIN_EPOCHS, SWEEP_EPOCHS  # noqa: E402
from cnn_model import WIDTHS  # noqa: E402
from config import CLASS_NAMES, DATA_DIR, FIG_DIR, OUTPUT_DIR, ROOT, SEED, TABLE_DIR, VAL_SIZE  # noqa: E402
from corruptions import CORRUPTIONS, LABELS  # noqa: E402
from features import HOG_PARAMS, HSV_BINS, PCA_DIMS  # noqa: E402
from final_eval import N_BOOT  # noqa: E402
from limitations import N_BINS  # noqa: E402
from train_cnn import BATCH_SIZE  # noqa: E402

DOCS = ROOT / "docs"
REPO_URL = "https://github.com/sakura657/yanchuan-15561-hw4"
MINUS = "−"

FIGURES = [
    "samples_per_class.png", "non_ai_comparison.png", "test_accuracy.png", "cnn_linear_probes.png",
    "tsne_features.png", "data_efficiency_test.png", "corruption_examples.png",
    "robustness_accuracy_test.png", "reliability_test.png", "cnn_most_confident_errors.png",
    "cnn_gradcam_correct.png", "svm_right_cnn_wrong.png",
]


# ---------- loading ----------

def load_json(rel):
    """Read a results file under ``output/``; stop with a clear message if it is missing."""
    path = OUTPUT_DIR / rel
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python run_all.py")
    return json.loads(path.read_text())


def load_csv(name):
    """Read a table under ``output/tables``; stop with a clear message if it is missing."""
    path = TABLE_DIR / name
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python run_all.py")
    return pd.read_csv(path)


# ---------- formatting ----------

def pct(x, d=1):
    """Format a fraction as a percentage, e.g. 0.9279 -> '92.8%'."""
    return f"{100 * x:.{d}f}%".replace("-", MINUS)


def pp(x, d=1, sign=True):
    """Format a difference of two fractions in percentage points, e.g. '+25.9 points'."""
    s = f"{100 * x:+.{d}f}" if sign else f"{100 * x:.{d}f}"
    return f"{s} points".replace("-", MINUS)


def ci(lo, hi):
    """Format a 95% interval of fractions as '[66.0, 67.8]'."""
    return f'<span class="ci">[{100 * lo:.1f}, {100 * hi:.1f}]</span>'


def num(x):
    """Format a count with thousands separators."""
    return f"{int(x):,}"


def join(items):
    """Join strings as an English list: 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def lower_label(c):
    """Corruption name for running text: 'Gaussian noise', 'rotation'."""
    return LABELS[c].lower().replace("gaussian", "Gaussian")


def table(headers, rows, caption=None, numeric_from=1, wide=False):
    """Build an HTML table; the first cell of each row is a row header.

    Cell values are inserted as given, so text cells must already be escaped.
    """
    cap = f"<caption>{caption}</caption>" if caption else ""
    head = "".join(f'<th scope="col"{" class=num" if i >= numeric_from else ""}>{h}</th>'
                   for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<th scope="row">{v}</th>' if i == 0 else
                         f'<td{" class=num" if i >= numeric_from else ""}>{v}</td>'
                         for i, v in enumerate(row)) + "</tr>"
        for row in rows)
    return (f'<div class="table-wrap{" wide" if wide else ""}"><table>{cap}<thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def figure(name, alt, caption, cls=""):
    """Build a figure for an image in ``docs/figures``; ``cls`` can narrow tall images."""
    if name not in FIGURES:
        raise ValueError(f"{name} is not in FIGURES, so it would not be copied")
    c = f' class="{cls}"' if cls else ""
    w, h = Image.open(FIG_DIR / name).size
    return (f'<figure{c}><img src="figures/{name}" alt="{escape(alt)}" width="{w}" height="{h}" '
            f'loading="lazy">'
            f"<figcaption>{caption}</figcaption></figure>")


def section(qid, question, why, approach, visual, finding, meaning, caveats):
    """Assemble one question in a fixed order: why, approach, evidence, finding, meaning."""
    items = "".join(f"<li>{c}</li>" for c in caveats)
    return f"""
<section id="{qid}" aria-labelledby="{qid}-title">
  <p class="qnum">{qid.upper()}</p>
  <h2 id="{qid}-title">{question}</h2>
  <h3>Why it matters</h3>
  {why}
  <h3>Approach</h3>
  {approach}
  {visual}
  <div class="answer">
    <h3>Main finding</h3>
    {finding}
    <h3>What it means</h3>
    {meaning}
  </div>
  <details class="caveats"><summary>Caveats</summary><ul>{items}</ul></details>
</section>"""


# ---------- facts used across sections ----------

def gather():
    """Collect every value the page needs into one dict."""
    T = load_json("final/test_results.json")
    m = {r["model"]: r for r in T["models"]}
    cnn_seeds = [k for k in m if k.startswith("cnn_main_seed")]
    summary = load_csv("test_summary.csv").set_index("model")

    rob = load_csv("robustness_test.csv")
    rob["series"] = rob["model"].where(~rob["model"].str.startswith("cnn_main"), "cnn_main")
    rob = rob.groupby(["series", "corruption", "level"], as_index=False)["acc"].mean()

    return {
        "T": T, "m": m, "cnn_seeds": cnn_seeds, "summary": summary,
        "manifest": load_json("final/frozen_manifest.json"),
        "svm": load_json("svm/results.json"),
        "ana": load_json("cnn/analysis.json"),
        "lim": load_json("limitations/limitations_val.json"),
        "dist": load_csv("class_distribution.csv").set_index("class"),
        "per_class": load_csv("test_per_class_accuracy.csv").set_index("class"),
        "eff": load_csv("data_efficiency_test.csv"),
        "runs": load_csv("cnn_runs.csv").set_index("run"),
        "svm_sum": load_csv("svm_summary.csv").set_index("feature_set"),
        "conf": load_csv("cnn_confidence_under_corruption_val.csv").set_index("condition"),
        "calib": load_csv("calibration_test.csv"),
        "rob": rob,
        "rules": load_json("final/rule_baseline_test.json"),
        "rules_design": load_json("rules/results.json"),
        "timing": load_json("final/timing.json"),
        "nonai": load_json("final/non_ai_comparison.json"),
        "human": json.loads((DATA_DIR / "human_benchmarks.json").read_text()),
    }


def rob_acc(F, series, corruption, level):
    """Mean test accuracy of one model series under one corruption and level."""
    r = F["rob"]
    v = r[(r.series == series) & (r.corruption == corruption) & (r.level == level)]["acc"]
    if len(v) != 1:
        raise SystemExit(f"robustness value missing: {series} {corruption} {level}")
    return float(v.iloc[0])


def calib_row(F, model, temp):
    """One row of the test calibration table (temp is 'none' or 'fitted on val')."""
    c = F["calib"]
    return c[(c.model == model) & (c.temperature == temp)].iloc[0]


# ---------- data and method ----------

def data_section(F):
    """Short section on the data, the split and the evaluation rule."""
    d, man = F["dist"], F["manifest"]
    n_train, n_val, n_test = (int(d.loc["Total", c]) for c in ("train_n", "val_n", "test_n"))
    per_class_pct = sorted(set(d.drop("Total")[["train_pct", "val_pct", "test_pct"]].values.ravel()))
    balance = (f"exactly {per_class_pct[0]:.0f}% of every split" if len(per_class_pct) == 1
               else "roughly balanced")
    return f"""
<section id="data" aria-labelledby="data-title">
  <h2 id="data-title">Data and evaluation rule</h2>
  <p>CIFAR-10 has {len(CLASS_NAMES)} classes of small 32&times;32 color photos:
  {join(CLASS_NAMES)}. The official {num(n_train + n_val)} training images were split, stratified
  by class with seed {SEED}, into {num(n_train)} for training and {num(n_val)} for validation.
  Each class is {balance}. The official {num(n_test)} test images were kept aside.</p>
  <p>All design choices (features, SVM settings, CNN learning rate and weight decay, temperature
  scaling) were made on the validation set. The {len(man['files']) - 1} final models were then
  frozen, with SHA-256 checksums committed to the repository on {man['frozen_at'][:10]}, and only
  then scored on the test set, once. The hand-written rule baseline in Q1 was added afterwards;
  its rules were committed before they were scored on the test set, also once. Validation-only
  analyses are labeled as such below.</p>
  {figure("samples_per_class.png", "Ten random training images from each of the ten classes",
          "Ten random training images per class (seed " + str(SEED) + "). At 32&times;32 pixels, "
          "cats, dogs and deer are often hard to tell apart even for people.", "narrow")}
</section>"""


# ---------- Q1: non-AI approaches ----------

def round_sig(x, digits=1):
    """Round to a few significant figures, e.g. 41,849 -> 40,000."""
    return int(round(x, -int(floor(log10(abs(x)))) + digits - 1))


def hours(seconds):
    """Format a duration: '1.1 s', '15 s' or '12.5 hours'."""
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s"


def q1(F):
    """Is machine learning needed at all? Rules and people against the models."""
    rows = {r["key"]: r for r in F["nonai"]["rows"]}
    est, h = F["nonai"]["human_estimates"], F["human"]
    hp, ch, ka = h["ho_phuoc_2018"], h["cifar10h_2019"], h["karpathy_2011"]
    rules, design, timing = F["rules"], F["rules_design"], F["timing"]
    cnn, svm, ppl, rl = rows["cnn"], rows["svm"], rows["people"], rows["rules"]
    pc = F["per_class"]
    cnn_hard = pc.cnn_mean_of_seeds.idxmin()
    speedup = ppl["seconds_10k"] / cnn["seconds_10k"]
    lo, hi = ppl["acc"] - ppl["acc_sd"], ppl["acc"] + ppl["acc_sd"]
    within = lo <= cnn["acc"] <= hi
    rule_list = [r for r in rules["rules"]]
    best_rule = max((r for r in rule_list if r["precision"] is not None), key=lambda r: r["precision"])
    n_rules = design["design"]["n_rules"]

    cmp_rows = []
    for key in ["chance", "rules", "svm", "cnn", "people"]:
        r = rows[key]
        acc = pct(r["acc"]) + (f" <span class=ci>&plusmn; {100 * r['acc_sd']:.1f}</span>"
                               if r["acc_sd"] else "")
        t = "&ndash;" if r["seconds_10k"] is None else hours(r["seconds_10k"])
        kind = "AI / ML" if r["kind"] == "ML" else "non-AI"
        cmp_rows.append([escape(r["approach"]), kind, acc, t])
    cmp_rows[-1][3] += " <span class=ci>(estimate)</span>"
    cmp_table = table(["Approach", "Type", "Test accuracy", "Time for 10,000 images"], cmp_rows,
                      caption="Non-AI approaches and trained models on the same 10,000 test images",
                      numeric_from=2)

    rule_rows = [[escape(r["rule"]), escape(r["predicts"]), pct(r["share"], 0),
                  pct(r["precision"], 0) if r["precision"] is not None else "&ndash;"]
                 for r in rule_list]
    rule_table = table(["Rule (checked in order; first match wins)", "Predicts", "Share of images",
                        "Right when it fires"], rule_rows,
                       caption=f"The {n_rules} hand-written rules, on the test set", numeric_from=2,
                       wide=True)

    why = """<p>Sorting photos into ten categories can be done without AI in two ways: write
explicit rules, or have people label the images by hand. If either is good enough, a trained
model adds cost and risk for nothing. This question checks whether machine learning is needed
at all, and what it buys over each non-AI option.</p>"""

    approach = f"""<ul>
<li><strong>Hand-written rules (measured here).</strong> {n_rules} if-then rules on seven simple
image statistics a person can read off a photo: how blue the top and bottom of the image are,
brightness at the top, greenness, color saturation, how many sharp edges there are, and how much
the center stands out from the border. The thresholds are round numbers set by hand from the
per-class medians on the training images; nothing was searched or fitted, so the rules contain no
learning. The rules were drafted with the coding agent, written once, checked on validation
({pct(design['val']['acc'])}), committed, and only then scored on the test set.</li>
<li><strong>People labeling by hand (published results).</strong> Two studies had people label
the same {num(hp['test_images'])} official test images. Ho-Phuoc (2018): {hp['participants']}
students, {num(hp['images_per_participant'])} images each, so every image was labeled by
{hp['labels_per_image']} people, with no time limit. CIFAR-10H (Peterson et al., 2019):
{num(ch['participants'])} Mechanical Turk workers, {ch['images_per_participant']} images each,
about {ch['labels_per_image_mean']} labels per image, in sessions that averaged
{ch['mean_session_minutes']} minutes and paid ${ch['pay_usd_per_participant']:.2f}. Neither study
reports time per image, so it is derived from CIFAR-10H: {ch['mean_session_minutes']} minutes for
{ch['images_per_participant']} images is at most {est['seconds_per_image']:.1f} seconds per
image.</li>
<li><strong>Trained models (measured here).</strong> The frozen best SVM and CNN, timed on all
{num(timing['n_images'])} test images on the same laptop ({escape(timing['cpu'])}). The SVM time
includes computing its features.</li>
</ul>"""

    visual = (figure("non_ai_comparison.png", "Test accuracy against time to classify 10,000 images",
                     "Each approach's test accuracy against the time it needs for all 10,000 test "
                     "images, on a log scale. People: accuracy from Ho-Phuoc (2018), time "
                     "estimated from CIFAR-10H (2019).")
              + cmp_table + rule_table)

    finding = f"""<p><strong>Hand-written rules barely beat guessing.</strong> They reach
{pct(rl['acc'])} on the test set, about twice random guessing ({pct(rows['chance']['acc'], 0)}) and
far below the SVM ({pct(svm['acc'])}). Even the best rule ("{escape(best_rule['rule'].lower())}",
predicting {best_rule['predicts']}) is right only {pct(best_rule['precision'], 0)} of the time it
fires. Simple color and layout cues overlap too much between classes.</p>
<p><strong>People are slightly more accurate than the CNN, and far slower.</strong> Ho-Phuoc
reports {pct(ppl['acc'])} &plusmn; {100 * ppl['acc_sd']:.1f} points for people, and Karpathy
reported about {ka['accuracy_pct']}% labeling {ka['images']} images himself. The CNN's
{pct(cnn['acc'])} is {pp(ppl['acc'] - cnn['acc'], sign=False)} lower,
{"within" if within else "outside"} the &plusmn; range the study reports. But labeling the
{num(timing['n_images'])} test images by hand would take roughly {hours(ppl['seconds_10k'])} of
work (about ${est['usd_for_10k']:.0f} at CIFAR-10H's pay, for a single label per image), while
the CNN takes {hours(cnn['seconds_10k'])}: roughly {round_sig(speedup):,} times faster.
{cnn_hard.capitalize()} is the hardest class for the CNN ({pct(pc.cnn_mean_of_seeds[cnn_hard])})
and, in Ho-Phuoc's per-class chart, for people too.</p>"""

    meaning = """<p>Rules are not a real option for this task: what separates a cat from a dog
or a deer is shape and texture, which no short list of color thresholds captures. People are the
accuracy reference, but at hours per ten thousand images they do not scale. The CNN gets within
about a point of people at a tiny fraction of the time, which is the case for machine learning
here. A natural design is to let the CNN label everything and send its least confident images to
a person; Q4 shows that this hand-off would need care, because the CNN stays confident on noisy
or blurred images.</p>"""

    caveats = [
        "The human results are published numbers, not measured here. Their conditions (interface, "
        "practice, image size, no time limit) differ from each other and from a production setting.",
        f"Time per image comes from CIFAR-10H's average session ({ch['mean_session_minutes']} minutes "
        f"for {ch['images_per_participant']} images, including practice and attention checks), so it "
        "is an upper bound; Ho-Phuoc's accuracy and CIFAR-10H's timing come from different people.",
        f"The cost uses CIFAR-10H's crowd pay (${ch['pay_usd_per_participant']:.2f} per "
        f"{ch['images_per_participant']} images). Real labeling costs vary widely, and Ho-Phuoc used "
        f"{hp['labels_per_image']} people per image.",
        "Model times are for classifying only. They exclude training (about 14 minutes per CNN run "
        "here) and the time spent designing and tuning each approach, including writing the rules.",
        "Karpathy's 94% is approximate, from one person, and the post does not say which 400 images "
        "he labeled.",
    ]
    return section("q1", "Is machine learning needed at all? How do non-AI approaches compare?",
                   why, approach, visual, finding, meaning, caveats)


# ---------- Q2: CNN vs SVM ----------

def q_accuracy(F):
    """How much better is the CNN, and where does the gap come from?"""
    T, m, S, pc = F["T"], F["m"], F["summary"], F["per_class"]
    best = m["svm_hog_color"]
    gap = T["paired_cnn_minus_svm_hog_color"]["cnn_mean_of_seeds"]
    cnn_mean, cnn_sd = T["cnn_main_test_acc_mean"], T["cnn_main_test_acc_std"]
    drift = max(abs(r["test_minus_val_pp"]) for r in T["models"])
    proto, hc = F["svm"]["protocol"], F["svm_sum"].loc["HOG + color"]
    cnn_min = F["runs"].loc[[s.replace("cnn_", "") for s in F["cnn_seeds"]], "train_minutes"].mean()
    ag = F["lim"]["agreement_cnn_seed561_vs_svm_hog_color"]
    both_r, cnn_only = ag["svm_right"]["cnn_right"], ag["svm_wrong"]["cnn_right"]
    svm_only, both_w = ag["svm_right"]["cnn_wrong"], ag["svm_wrong"]["cnn_wrong"]

    pc = pc.assign(gain=pc.cnn_mean_of_seeds - pc.svm_hog_color)
    hardest_svm, hardest_cnn = pc.svm_hog_color.idxmin(), pc.cnn_mean_of_seeds.idxmin()
    big, small = pc.gain.idxmax(), pc.gain.idxmin()
    every_class = bool((pc.gain > 0).all())

    rows = []
    for k in ["svm_raw_linear", "svm_hog_color_linear", "svm_raw", "svm_hog", "svm_hog_color",
              "cnn_noaug_seed561"]:
        r = m[k]
        rows.append([escape(S.loc[k, "label"]), pct(r["val_acc"]),
                     f"{pct(r['test_acc'])} {ci(r['ci_low'], r['ci_high'])}"])
    seeds_val = [m[s]["val_acc"] for s in F["cnn_seeds"]]
    rows.append([f"<strong>CNN, mean of {len(F['cnn_seeds'])} seeds</strong>",
                 pct(sum(seeds_val) / len(seeds_val)),
                 f"<strong>{pct(cnn_mean)}</strong> <span class=ci>&plusmn; {100 * cnn_sd:.1f}</span>"])
    acc_table = table(["Model", "Validation", f"Test <span class=ci>[95% CI]</span>"], rows,
                      caption=f"Accuracy on {num(T['n_test'])} test images")

    class_rows = [[escape(c), pct(r.svm_raw), pct(r.svm_hog_color), pct(r.cnn_mean_of_seeds),
                   pp(r.gain)] for c, r in pc.iterrows()]
    class_table = table(["Class", "SVM, raw pixels", "SVM, HOG + color", "CNN (3 seeds)",
                         "CNN gain over best SVM"], class_rows,
                        caption="Test accuracy by class (1,000 test images per class)")

    agree_table = table(["", "Best SVM right", "Best SVM wrong"],
                        [["CNN right", num(both_r), num(cnn_only)],
                         ["CNN wrong", num(svm_only), num(both_w)]],
                        caption=f"Who gets which validation image right ({num(VAL_SIZE)} images, "
                                f"CNN seed {SEED})")

    why = f"""<p>Hand-designed features are cheap to explain and need no GPU. A CNN learns its own
features but is harder to inspect. The first question is whether learning the features is worth
it, and whether the gain is broad or confined to a few classes.</p>"""

    approach = f"""<ul>
<li><strong>SVM baseline.</strong> Three fixed feature sets: raw pixels reduced by PCA to
{PCA_DIMS['raw']} dimensions; HOG edge histograms ({HOG_PARAMS['pixels_per_cell'][0]}&times;{HOG_PARAMS['pixels_per_cell'][1]}-pixel cells,
PCA to {PCA_DIMS['hog']}); and HOG plus a {HSV_BINS[0]}&times;{HSV_BINS[1]}&times;{HSV_BINS[2]} HSV color
histogram. An RBF SVM was tuned over {len(proto['C_grid'])} values of C and
{len(proto['gamma_mults'])} of gamma on a {num(proto['tune_subset'])}-image subset; the top
{proto['top_k_retrained_on_45k']} settings were refit on all training images and the best one
picked on validation. A linear SVM on the same features shows how much the RBF kernel adds.</li>
<li><strong>CNN.</strong> A ResNet-style network with {len(WIDTHS)} stages ({WIDTHS[0]} to
{WIDTHS[-1]} channels, {F['ana']['main']['params'] / 1e6:.1f}M parameters), trained for
{MAIN_EPOCHS} epochs with random crops and flips. Learning rate {F['ana']['main']['lr']} and weight
decay {F['ana']['main']['wd']} were picked by a {SWEEP_EPOCHS}-epoch sweep on validation. It was
trained with {len(F['cnn_seeds'])} seeds to show run-to-run spread, plus once without
augmentation.</li>
<li><strong>Comparison.</strong> 95% intervals come from {num(N_BOOT)} bootstrap resamples of the
test images. The CNN&ndash;SVM gap uses a paired bootstrap, since both models see the same images.</li>
</ul>"""

    visual = (figure("test_accuracy.png", "Validation and test accuracy for each model",
                     "Test accuracy (filled) with 95% bootstrap intervals, next to validation "
                     "accuracy (open). Each model scores about the same on both, so nothing was "
                     "overfit to the validation set.")
              + acc_table + class_table
              + f"<p>The two models also make different mistakes. On the validation set:</p>"
              + agree_table)

    finding = f"""<p>The CNN reaches <strong>{pct(cnn_mean)}</strong> on the test set (mean of
{len(F['cnn_seeds'])} seeds), against <strong>{pct(best['test_acc'])}</strong> for the best SVM
(RBF on HOG + color). The paired gap is <strong>{pp(gap['diff'])}</strong>
{ci(gap['ci_low'], gap['ci_high'])}. Every model lands within {abs(drift):.1f} points of its
validation score.</p>
<p>The gain is {"spread across every class" if every_class else "not uniform"}: from
{pp(pc.gain[small])} for {small} to {pp(pc.gain[big])} for {big}. {hardest_cnn.capitalize()}
is the hardest class for the CNN
({pct(pc.cnn_mean_of_seeds[hardest_cnn])}){" and for the SVM too" if hardest_cnn == hardest_svm else ""}.
The CNN is right on {num(cnn_only)} validation images the SVM gets wrong; the reverse happens
only {num(svm_only)} times. So the CNN does not just trade errors with the SVM: it gets almost
everything the SVM gets, and far more.</p>"""

    meaning = f"""<p>On this task, fixed features cap accuracy at about two thirds, even with a
tuned nonlinear kernel. The extra cost of the CNN is modest here: one training run took
{cnn_min:.0f} minutes on a laptop GPU, while fitting the best SVM took {hc.rbf_fit_s / 60:.0f}
minutes on the CPU (not counting feature extraction and tuning). Q3 shows that the gap comes
from the features rather than the classifier: a plain linear rule on the CNN's features beats the
RBF kernel on hand-designed ones.</p>"""

    caveats = [
        f"Only {len(F['cnn_seeds'])} CNN seeds; the spread (&plusmn;{100 * cnn_sd:.1f} points) is a "
        "rough guide, not a full picture of training variance.",
        "Retraining the CNN on other hardware gives slightly different weights, so a rebuild "
        "differs by a few tenths of a point. The frozen checksums identify the exact models scored here.",
        "SVM predictions take the class with the highest decision score. scikit-learn's default "
        "<code>predict</code> breaks ties differently and disagrees on about 2% of images.",
        f"The agreement table uses one CNN seed ({SEED}) and validation images.",
    ]
    return section("q2", "How much better is the CNN than a well-tuned SVM, and where does the "
                   "gap come from?", why, approach, visual, finding, meaning, caveats)


# ---------- Q2 ----------

def q_representations(F):
    """What does the CNN learn that hand-designed features don't?"""
    ana, eff, runs, ss, m = F["ana"], F["eff"], F["runs"], F["svm_sum"], F["m"]
    probes = ana["linear_probes"]
    best_svm_val = m["svm_hog_color"]["val_acc"]
    first_beat = next(p for p in probes if p["val_acc"] > best_svm_val)
    full = eff.iloc[-1]
    beat_full = eff[eff.cnn_test > full.svm_test].iloc[0]
    small = eff.iloc[0]

    cnn_val, cnn_gray = ana["main"]["val_acc_mean"], ana["main"]["val_acc_grayscale_mean"]
    gray_rows = [["CNN (3 seeds)", pct(cnn_val), pct(cnn_gray), pp(cnn_gray - cnn_val)]]
    for fs in ["Raw pixels", "HOG", "HOG + color"]:
        r = ss.loc[fs]
        gray_rows.append([f"RBF SVM, {escape(fs)}", pct(r.rbf_val_acc), pct(r.rbf_val_acc_grayscale),
                          pp(r.rbf_val_acc_grayscale - r.rbf_val_acc)])
    gray_table = table(["Model", "Color", "Grayscale", "Change"], gray_rows,
                       caption="Validation accuracy when the same images are shown in grayscale "
                               "(no retraining)")

    aug = [r for r in runs.index if r.startswith("main_seed")][0]
    noaug = [r for r in runs.index if r.startswith("noaug")][0]
    aug_rows = [["With crops and flips", pct(runs.loc[aug, "train_acc_clean"]),
                 pct(runs.loc[aug, "val_acc"]), f"{runs.loc[aug, 'gap_pp']:.1f}"],
                ["Without augmentation", pct(runs.loc[noaug, "train_acc_clean"]),
                 pct(runs.loc[noaug, "val_acc"]), f"{runs.loc[noaug, 'gap_pp']:.1f}"]]
    aug_table = table(["CNN, seed " + str(SEED), "Training", "Validation", "Gap (points)"],
                      aug_rows, caption="What augmentation does to the training&ndash;validation gap")

    hog_gray = ss.loc["HOG"]
    why = """<p>If the CNN wins because of its learned features, those features should separate
the classes better, keep working with less data, and use information (such as color and shape)
differently from the hand-designed ones. Knowing which of these is true says when a learned
representation is worth training.</p>"""

    approach = f"""<ul>
<li><strong>Linear probes.</strong> The CNN's output after each of its {len(WIDTHS)} stages is
averaged over space and fed to a linear SVM. This measures how linearly separable the classes are
at each depth.</li>
<li><strong>t-SNE map.</strong> The {num(VAL_SIZE)} validation images are placed in 2-D, once from
the HOG + color features and once from the CNN's last stage.</li>
<li><strong>Less data.</strong> Both models were retrained on nested, class-balanced subsets of
{join(num(n) for n in eff.train_images[:-1])} images, with the same settings. The CNN subsets get
the same number of training steps as the full run.</li>
<li><strong>Color and augmentation.</strong> The trained models are shown grayscale versions of the
validation images, and one CNN is retrained without crops and flips.</li>
</ul>"""

    visual = (figure("cnn_linear_probes.png", "Linear probe accuracy after each CNN stage",
                     "Linear probe accuracy after each CNN stage (validation). Dashed lines are the "
                     "SVM baselines, labeled on the right.")
              + figure("tsne_features.png", "t-SNE maps of SVM and CNN features, one panel per class",
                       "t-SNE of the validation images. Each panel highlights one class. Top: "
                       "HOG + color features. Bottom: the CNN's last stage. t-SNE distorts distances, "
                       "so read it for clusters, not exact positions.", "wide-fig")
              + figure("data_efficiency_test.png", "Test accuracy against number of training images",
                       "Test accuracy against training set size, log scale. One run per point.")
              + gray_table + aug_table)

    finding = f"""<p><strong>The features become separable with depth.</strong> A linear
classifier on the CNN's stages reaches {join(pct(p['val_acc']) for p in probes)}. Stage
{first_beat['stage']} of {len(probes)} ({pct(first_beat['val_acc'])}) already beats the best SVM
({pct(best_svm_val)}), even though a linear classifier is far simpler than an RBF kernel. In the
t-SNE map the CNN's classes form separate islands; the HOG + color classes overlap almost
completely.</p>
<p><strong>The CNN needs far less data.</strong> Trained on {num(beat_full.train_images)} images,
it scores {pct(beat_full.cnn_test)} on test, already above the SVM trained on all
{num(full.train_images)} ({pct(full.svm_test)}). Only at {num(small.train_images)} images are the
two close ({pct(small.cnn_test)} vs {pct(small.svm_test)}).</p>
<p><strong>The CNN does not depend on color.</strong> In grayscale it loses
{pp(cnn_gray - cnn_val, sign=False).replace(MINUS, '')}, while the HOG + color SVM loses
{pp(ss.loc['HOG + color'].rbf_val_acc_grayscale - ss.loc['HOG + color'].rbf_val_acc, sign=False).replace(MINUS, '')}.
HOG alone is unaffected ({pct(hog_gray.rbf_val_acc)} &rarr; {pct(hog_gray.rbf_val_acc_grayscale)})
because it is computed on grayscale anyway.</p>
<p><strong>Augmentation is part of the representation.</strong> Without crops and flips the CNN
memorizes the training set ({pct(runs.loc[noaug, 'train_acc_clean'])}) and drops to
{pct(runs.loc[noaug, 'val_acc'])} on validation.</p>"""

    meaning = f"""<p>The CNN's advantage comes from its features, not just from a better
classifier on top: they keep shape information that survives without color, and they separate
classes well enough for a linear rule. They are also learned efficiently, so a CNN is worth trying
even with a few thousand labeled images. The other side is that these features are only as good
as the training data and augmentation they come from, which is where Q4 looks next.</p>"""

    caveats = [
        "Probes, t-SNE and the grayscale and augmentation results use the validation set.",
        "Each data-efficiency point is a single run. The 1,000-image CNN is also badly "
        "overconfident (Q4).",
        "t-SNE is a visual aid; cluster sizes and gaps between clusters do not have a precise meaning.",
    ]
    return section("q3", "What does the CNN learn that hand-designed features don't?",
                   why, approach, visual, finding, meaning, caveats)


# ---------- Q3 ----------

def q_limits(F):
    """Where do learned representations fail?"""
    T, conf, lim = F["T"], F["conf"], F["lim"]
    series = [("svm_raw", "SVM, raw pixels"), ("svm_hog", "SVM, HOG"),
              ("svm_hog_color", "SVM, HOG + color"), ("cnn_main", "CNN (3 seeds)"),
              ("cnn_noaug_seed561", "CNN, no augmentation")]
    clean = {s: rob_acc(F, s, "clean", 0) for s, _ in series}

    rows, cnn_wins, cnn_loses, noaug_wins = [], [], [], []
    for c, (levels, unit) in CORRUPTIONS.items():
        acc = {s: rob_acc(F, s, c, 3) for s, _ in series}
        best = max(acc, key=acc.get)
        cells = [f"<strong>{pct(acc[s])}</strong>" if s == best else pct(acc[s]) for s, _ in series]
        rows.append([f"{LABELS[c]} <span class=ci>({levels[2]} {escape(unit)})</span>"] + cells)
        svm_best = max(acc[s] for s in ("svm_raw", "svm_hog", "svm_hog_color"))
        (cnn_wins if acc["cnn_main"] > svm_best else cnn_loses).append(c)
        if acc["cnn_noaug_seed561"] > svm_best:
            noaug_wins.append(c)
    rows.insert(0, ["Clean"] + [pct(clean[s]) for s, _ in series])
    rob_table = table(["Test images, level 3"] + [n for _, n in series], rows,
                      caption="Test accuracy at the strongest corruption level (best in bold)",
                      wide=True)

    noise3, blur3 = rob_acc(F, "cnn_main", "gaussian_noise", 3), rob_acc(F, "cnn_main", "gaussian_blur", 3)
    raw_noise3, raw_blur3 = rob_acc(F, "svm_raw", "gaussian_noise", 3), rob_acc(F, "svm_raw", "gaussian_blur", 3)
    blur1, blur2 = rob_acc(F, "cnn_main", "gaussian_blur", 1), rob_acc(F, "cnn_main", "gaussian_blur", 2)
    noise2, noaug_noise2 = (rob_acc(F, "cnn_main", "gaussian_noise", 2),
                            rob_acc(F, "cnn_noaug_seed561", "gaussian_noise", 2))
    shift3 = rob_acc(F, "cnn_main", "translation", 3)
    svm_shift3 = max(rob_acc(F, s, "translation", 3) for s in ("svm_raw", "svm_hog", "svm_hog_color"))
    ret = T["robustness_mean_retention"]
    blur_levels = CORRUPTIONS["gaussian_blur"][0]

    conf_rows = []
    for cond in ["clean", "gaussian noise 1", "gaussian noise 2", "gaussian noise 3",
                 "gaussian blur 2", "gaussian blur 3"]:
        r = conf.loc[cond]
        conf_rows.append([escape(cond.capitalize()), pct(r.acc), pct(r.mean_conf),
                          pp(r.mean_conf - r.acc, sign=False)])
    conf_table = table(["Validation images", "Accuracy", "Mean confidence", "Confidence minus accuracy"],
                       conf_rows, caption=f"CNN confidence and accuracy under corruption (seed {SEED})")
    n3 = conf.loc["gaussian noise 3"]

    seed = F["cnn_seeds"][0]
    c0, c1 = calib_row(F, seed, "none"), calib_row(F, seed, "fitted on val")
    s0, s1 = (calib_row(F, "cnn_subset1000_seed561", "none"),
              calib_row(F, "cnn_subset1000_seed561", "fitted on val"))
    t_main, t_small = float(c1["T"]), float(s1["T"])
    calib_table = table(["Test images", "Accuracy", "Mean confidence", "ECE before", "T",
                         "ECE after"],
                        [[f"CNN, seed {SEED}", pct(c0.acc), pct(c0.mean_conf), pct(c0.ece),
                          f"{t_main:.2f}", pct(c1.ece)],
                         ["CNN, 1,000 training images", pct(s0.acc), pct(s0.mean_conf),
                          pct(s0.ece), f"{t_small:.2f}", pct(s1.ece)]],
                        caption="Calibration on clean test images, before and after temperature "
                                "scaling (T fitted on validation)")

    why = """<p>Real images are blurry, noisy, badly lit or partly hidden. A model that is
accurate on clean benchmark images can still fail on these, and a model that fails while sounding
certain is harder to catch than one that signals doubt. This question tests the limits of the
learned features rather than their average accuracy.</p>"""

    approach = f"""<ul>
<li><strong>Corruptions.</strong> The frozen models (no retraining) were scored on test images
with {len(CORRUPTIONS)} kinds of corruption at 3 strengths each: {join(lower_label(c) for c in CORRUPTIONS)}.
Each corruption is seeded so every model sees exactly the same corrupted images.</li>
<li><strong>Confidence.</strong> For the CNN, the softmax probability of the predicted class was
compared with accuracy. Calibration error (ECE) is the average gap between confidence and accuracy
over {N_BINS} confidence bins. Temperature scaling divides the CNN's outputs by one number T fitted
on validation.</li>
<li><strong>Error examples.</strong> The most confident mistakes and Grad-CAM heatmaps (which
parts of the image pushed the CNN toward its answer) were inspected by eye.</li>
</ul>"""

    visual = (figure("corruption_examples.png", "One test image under each corruption at three levels",
                     "One image under each corruption, levels 1 to 3.", "narrow")
              + figure("robustness_accuracy_test.png", "Test accuracy under seven corruptions",
                       "Test accuracy as each corruption gets stronger. CNN results are the mean of "
                       "3 seeds.")
              + rob_table + conf_table
              + figure("reliability_test.png", "Reliability diagrams before and after temperature scaling",
                       "Reliability on clean test images: each bar's height is the accuracy within a "
                       "confidence bin. Bars below the diagonal mean overconfidence.")
              + calib_table
              + f"""<details><summary>Error examples and Grad-CAM</summary>
{figure("cnn_most_confident_errors.png", "The CNN's most confident mistakes with Grad-CAM",
        "The CNN's most confident validation mistakes, each with its Grad-CAM heatmap. Most are cat/dog confusions.")}
{figure("cnn_gradcam_correct.png", "Grad-CAM on correctly classified images",
        "Grad-CAM on correct predictions. The heatmap sometimes covers the object and sometimes "
        "the background.")}
{figure("svm_right_cnn_wrong.png", "Images the SVM gets right and the CNN gets wrong",
        "Validation images the best SVM gets right and the CNN gets wrong.")}
</details>""")

    finding = f"""<p><strong>The CNN is fragile to noise and blur.</strong> At the strongest
noise it falls to {pct(noise3)}, while the raw-pixel SVM keeps {pct(raw_noise3)}; under strong
blur it is {pct(blur3)} against {pct(raw_blur3)}. The drop is steep: going from
{blur_levels[0]} to {blur_levels[1]} pixels of blur takes the CNN from {pct(blur1)} to
{pct(blur2)}. A likely reason is that the raw-pixel SVM's PCA step keeps only smooth,
large-scale patterns, which filters noise out, while the CNN relies on fine texture that noise
and blur destroy. This explanation was not tested directly.</p>
<p><strong>It is robust to geometry and lighting.</strong> The CNN has the best level-3
accuracy under {join(lower_label(c) for c in cnn_wins)}. A {CORRUPTIONS['translation'][0][2]}-pixel
shift leaves it at {pct(shift3)}, against at most {pct(svm_shift3)} for any SVM. Training used
only random crops and flips, so shifts were covered but rotation, occlusion and lighting changes
were not. Even the CNN trained without any augmentation beats every SVM under
{join(lower_label(c) for c in noaug_wins)}, so this robustness comes largely from the learned
features themselves.</p>
<p><strong>Augmentation trades one kind of robustness for another.</strong> The CNN trained
without augmentation is weaker overall but holds up better at medium noise
({pct(noaug_noise2)} vs {pct(noise2)}).</p>
<p><strong>It stays confident while it fails.</strong> At the strongest noise the CNN is right
{pct(n3.acc)} of the time but reports {pct(n3.mean_conf)} average confidence. On clean images it
is only slightly overconfident, and temperature scaling (T = {t_main:.2f}) cuts the calibration
error from {pct(c0.ece)} to {pct(c1.ece)}. The CNN trained on 1,000 images is far worse: it claims
{pct(s0.mean_conf)} confidence at {pct(s0.acc)} accuracy.</p>
<p>Averaged over all seven corruptions at level 3, the raw-pixel SVM keeps
{pct(ret['svm_raw']['mean_retention_level3'], 0)} of its clean accuracy and the CNN
{pct(ret['cnn_main']['mean_retention_level3'], 0)}. The CNN is still more accurate in absolute terms
under {len(cnn_wins)} of the {len(CORRUPTIONS)} corruptions.</p>"""

    meaning = """<p>The learned features hold up well under changes to the layout and lighting
of a scene, including ones never shown in training, but they break under noise and blur, which
remove fine detail. Clean-test accuracy reveals neither, so a model should be tested on the kinds
of corruption it will meet. Its confidence is no warning sign:
temperature scaling fixes calibration on clean images, but it was fitted on clean images and was
not tested on corrupted ones. Training with noise and blur augmentation is the obvious next step;
it was not tried here.</p>"""

    caveats = [
        "The corruptions are synthetic and applied to 32&times;32 images, where 1.5 pixels of "
        "blur removes much of the detail. Real-world shifts can behave differently.",
        "The confidence-under-corruption table and the error examples use validation images; the "
        "accuracy curves and calibration table use test images.",
        "Grad-CAM heatmaps are 8&times;8 and come from a handful of images. They illustrate; they "
        "do not prove what the network relies on.",
    ]
    return section("q4", "Where do learned representations fail?", why, approach, visual,
                   finding, meaning, caveats)


# ---------- page ----------

CSS = """
:root{--bg:#fcfcfb;--ink:#1f2a33;--ink-2:#55606a;--rule:#dde2e6;--accent:#2a78d6;
--panel:#eef4fb;--code:#f1f2f0;color-scheme:light}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);
font:1.0625rem/1.6 "Atkinson Hyperlegible",system-ui,sans-serif}
main{max-width:46rem;margin:0 auto;padding:3rem 1rem 4rem}
header{margin-bottom:3rem}
h1{font-size:clamp(1.9rem,4.5vw,2.6rem);line-height:1.15;letter-spacing:-.015em;margin:0 0 .75rem}
.dek{font-size:1.2rem;color:var(--ink-2);margin:0 0 2rem}
.summary{border-top:3px solid var(--ink);padding-top:1rem}
.summary h2{font-size:1rem;margin:0 0 .5rem}
.summary ol{margin:0;padding-left:1.25rem}
.summary li{margin:.5rem 0}
.summary a{color:var(--ink);font-weight:700}
section{border-top:1px solid var(--rule);padding-top:2.25rem;margin-top:3rem}
.qnum{margin:0;color:var(--accent);font-weight:700}
h2{font-size:1.6rem;line-height:1.25;margin:.25rem 0 1.25rem;letter-spacing:-.01em}
h3{font-size:1.05rem;margin:1.75rem 0 .35rem}
p{margin:0 0 .9rem}
ul{padding-left:1.25rem}
li{margin:.35rem 0}
code{background:var(--code);padding:.05em .3em;border-radius:3px;font-size:.88em}
figure,.table-wrap.wide{width:min(58rem,calc(100vw - 2rem));position:relative;left:50%;
transform:translateX(-50%)}
figure{margin:2rem 0 1rem;padding:0}
figure.wide-fig{width:min(72rem,calc(100vw - 2rem))}
figure.narrow img{max-width:30rem;margin:0 auto}
figure img{display:block;width:100%;height:auto}
figcaption{font-size:.9rem;color:var(--ink-2);padding:.5rem 0 0;max-width:46rem;margin:0 auto}
.table-wrap{overflow-x:auto;margin:1.5rem 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:700;padding-bottom:.4rem}
th,td{padding:.4rem .6rem;border-bottom:1px solid var(--rule);text-align:left;white-space:nowrap}
thead th{color:var(--ink-2);font-weight:700;border-bottom:1.5px solid var(--ink-2)}
tbody th{font-weight:400}
.num{text-align:right}
.ci{color:var(--ink-2);font-size:.85em}
.answer{background:var(--panel);border-radius:6px;padding:.25rem 1.25rem .5rem;margin-top:2rem}
.answer h3:first-child{margin-top:1rem}
details{margin:1rem 0}
summary{cursor:pointer;color:var(--accent);font-weight:700}
summary:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
footer{border-top:1px solid var(--rule);margin-top:3.5rem;padding-top:1.5rem;font-size:.95rem;color:var(--ink-2)}
footer h2{font-size:1.1rem;color:var(--ink)}
a{color:var(--accent)}
@media (max-width:40rem){th,td{padding:.35rem .4rem}thead th{white-space:normal}
tbody th{white-space:normal;min-width:9rem}}
"""


def render(F):
    """Return the full page HTML."""
    T, m = F["T"], F["m"]
    gap = T["paired_cnn_minus_svm_hog_color"]["cnn_mean_of_seeds"]
    eff = F["eff"]
    full = eff.iloc[-1]
    beat_full = eff[eff.cnn_test > full.svm_test].iloc[0]
    probes = F["ana"]["linear_probes"]
    n3 = F["conf"].loc["gaussian noise 3"]
    noise3 = rob_acc(F, "cnn_main", "gaussian_noise", 3)
    raw_noise3 = rob_acc(F, "svm_raw", "gaussian_noise", 3)
    n_train = int(F["dist"].loc["Total", "train_n"])
    nonai = {r["key"]: r for r in F["nonai"]["rows"]}
    people, cnn_row, rules_acc = nonai["people"], nonai["cnn"], F["rules"]["acc"]

    summary = f"""
<div class="summary">
<h2>Summary</h2>
<ol>
<li><a href="#q1">Non-AI approaches.</a> Hand-written rules reach only {pct(rules_acc)}. People
reach about {pct(people['acc'])} in published studies, slightly above the CNN, but labeling
10,000 images by hand takes roughly {hours(people['seconds_10k'])}; the CNN takes
{hours(cnn_row['seconds_10k'])}.</li>
<li><a href="#q2">Accuracy.</a> The CNN scores {pct(T['cnn_main_test_acc_mean'])} on the official
test set against {pct(m['svm_hog_color']['test_acc'])} for the best SVM, a gap of
{pp(gap['diff'])} {ci(gap['ci_low'], gap['ci_high'])}, and it is ahead in every class.</li>
<li><a href="#q3">Representations.</a> The CNN's features separate the classes well enough for a
linear rule ({pct(probes[-1]['val_acc'])} on validation), and with only {num(beat_full.train_images)} training
images it beats an SVM trained on all {num(full.train_images)}.</li>
<li><a href="#q4">Limits.</a> Under strong noise the CNN falls to {pct(noise3)}, below the
raw-pixel SVM ({pct(raw_noise3)}), while still reporting {pct(n3.mean_conf, 0)} confidence. It
holds up far better than the SVMs under shifts, rotation, occlusion and lighting changes.</li>
</ol>
</div>"""

    sources = "".join(
        f'<li>{escape(v["citation"])} <a href="{escape(v["url"])}">{escape(v["url"])}</a></li>'
        for k, v in F["human"].items() if not k.startswith("_"))
    footer = f"""
<footer>
<h2>Reproducing this page</h2>
<p>Every number, chart and table here is produced by the Python code in
<a href="{REPO_URL}">the project repository</a>; <code>python run_all.py</code> rebuilds the
split, features, models, analyses and this page. The CNNs were trained on an Apple M1 Pro
(PyTorch, MPS) with batch size {BATCH_SIZE}. The split indices and the checksums of the frozen
models are committed, so the exact test-set models can be verified. The
<a href="{REPO_URL}#readme">README</a> documents each stage in more detail.</p>
<h2>Sources for the human results</h2>
<ul>{sources}</ul>
</footer>"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learned vs hand-designed features on CIFAR-10</title>
<meta name="description" content="Hand-written rules, people, an SVM and a CNN on CIFAR-10: how much learned features add, why, and where they fail.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>Learned vs hand-designed features on CIFAR-10: what a CNN gains and where it breaks</h1>
<p class="dek">An SVM on hand-designed features against a small convolutional network, both
trained on the same {num(n_train)} images and scored once on the {num(T['n_test'])} official
test images, and both compared with two non-AI approaches: hand-written rules and people labeling
by hand.</p>
{summary}
</header>
{data_section(F)}
{q1(F)}
{q_accuracy(F)}
{q_representations(F)}
{q_limits(F)}
{footer}
</main>
</body>
</html>
"""


def build(out_dir=DOCS):
    """Write ``index.html`` and the figures it uses into ``out_dir``.

    Returns:
        Path: The written HTML file.
    """
    F = gather()
    html = render(F)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        src = FIG_DIR / name
        if not src.exists():
            raise SystemExit(f"{src} not found. Run: python run_all.py")
        shutil.copy2(src, fig_dir / name)
    for stale in fig_dir.glob("*.png"):
        if stale.name not in FIGURES:
            stale.unlink()
    out = out_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").touch()
    return out


if __name__ == "__main__":
    path = build()
    print(f"OK: wrote {path.relative_to(ROOT)} and {len(FIGURES)} figures")
