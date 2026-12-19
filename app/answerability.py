"""Measured policy answerability; no evaluation labels are used at serving time."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

NAMES = (
    "original_cosine", "expanded_cosine", "cross_encoder_logit",
    "ranking_margin", "word_phrase_cosine", "character_cosine",
)
ATOL = 2e-5


class DecisionError(RuntimeError):
    """A missing or invalid measured decision input."""


def require(condition, message):
    if not condition:
        raise DecisionError(message)


def vector(value, names=NAMES):
    if isinstance(value, dict):
        value = [value[n] for n in names]
    a = np.asarray(value, dtype=float).reshape(-1)
    require(a.shape == (6,) and np.isfinite(a).all(), "Invalid feature vector")
    return a


def probability(model, features):
    x = vector(features)
    mean, scale, weights = (vector(model[k]) for k in ("scaler_mean", "scaler_scale", "coefficients"))
    require((scale > 0).all(), "Invalid scaling parameters")
    intercept = float(np.asarray(model["intercept"]).reshape(-1)[0])
    require(np.isfinite(intercept), "Invalid intercept")
    return float(expit(weights @ ((x - mean) / scale) + intercept))


def current_glossary():
    """Read the existing literal glossary; do not execute source text."""
    from app import support

    tree = ast.parse(Path(support.__file__).read_text())
    assistant = next(n for n in tree.body
                     if isinstance(n, ast.ClassDef) and n.name == "SupportAssistant")
    answer = next(n for n in assistant.body
                  if isinstance(n, ast.FunctionDef) and n.name == "answer")
    assignments = [
        n for n in ast.walk(answer) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "GLOSSARY" for t in n.targets)
    ]
    require(len(assignments) == 1, "Existing operational glossary not found")
    rules = ast.literal_eval(assignments[0].value)
    require(len(rules) == 15 and all(len(r) == 2 and all(isinstance(v, str) for v in r) for r in rules),
            "Unexpected operational glossary")
    return [list(r) for r in rules]


def expand_question(question, glossary):
    terms = [expansion for pattern, expansion in glossary
             if re.search(pattern, question, flags=re.IGNORECASE)]
    return question + " " + " ".join(dict.fromkeys(terms)) if terms else question


class FeatureExtractor:
    def __init__(self, index, glossary=None):
        self.index = index
        self.glossary = current_glossary() if glossary is None else glossary
        self.ids = list(index.documents)
        self.lexical = {}

    def lexical_score(self, feature, mode, question, expanded, selected):
        corpus, analyser, query = mode.split(":")
        key = feature, corpus, analyser
        if key not in self.lexical:
            texts = self.index.documents if corpus == "indexed" else self.index.policies
            options = {"sublinear_tf": True}
            if feature == "word_phrase_cosine":
                options["ngram_range"] = (1, 2)
                if analyser == "single":
                    options["token_pattern"] = r"(?u)\b\w+\b"
                elif analyser == "ascii":
                    options["token_pattern"] = r"[a-z0-9]+"
            else:
                options.update(analyzer=analyser, ngram_range=(3, 5))
            tfidf = TfidfVectorizer(**options)
            matrix = tfidf.fit_transform([texts[k] for k in self.ids])
            self.lexical[key] = tfidf, matrix
        tfidf, matrix = self.lexical[key]
        q = tfidf.transform([question if query == "original" else expanded])
        return float((q @ matrix[self.ids.index(selected)].T).toarray()[0, 0])

    def measure(self, question, modes=None):
        import torch
        index = self.index
        expanded = expand_question(question, self.glossary)
        ranking, expanded_top = index.rankings(expanded)
        ids = ranking["reranked"][:2]
        require(bool(ids), "No policy candidate")
        chosen = ids[0]
        original_top = index.dense(question)[0][1]
        model = index.reranker.model
        require(model is not None, "Local cross-encoder not available")
        options = {name: {} for name in NAMES}
        options["original_cosine"]["top"] = float(original_top)
        options["expanded_cosine"]["top"] = float(expanded_top)
        # Compare top-document versus selected-document cosine on development only.
        for name, query in (("original_cosine", question), ("expanded_cosine", expanded)):
            if modes is None or modes[name] == "selected":
                embedding = index.embedder.encode([query])[0]
                options[name]["selected"] = float(index.vectors[index.ids.index(chosen)] @ embedding)
        for mode, query in (("expanded", expanded), ("original", question)):
            if modes is not None and mode not in (modes["cross_encoder_logit"], modes["ranking_margin"]):
                continue
            logits = np.asarray(model.predict(
                [(query, index.documents[k]) for k in ids],
                activation_fn=torch.nn.Identity(), show_progress_bar=False,
            ), dtype=float).reshape(-1)
            require(len(logits) == len(ids) and np.isfinite(logits).all(), "Invalid cross-encoder scores")
            options["cross_encoder_logit"][mode] = float(logits[0])
            options["ranking_margin"][mode] = float(logits[0] - logits[1]) if len(ids) == 2 else 0.0
        for name, analysers in (("word_phrase_cosine", ("default", "single", "ascii")),
                                ("character_cosine", ("char_wb", "char"))):
            variants = [modes[name]] if modes is not None else [
                f"{corpus}:{analyser}:{query}"
                for corpus in ("indexed", "raw") for analyser in analysers
                for query in ("expanded", "original")
            ]
            for mode in variants:
                options[name][mode] = self.lexical_score(name, mode, question, expanded, chosen)
        return chosen, expanded, options

    def features(self, question, modes):
        chosen, expanded, options = self.measure(question, modes)
        return chosen, expanded, vector([options[n][modes[n]] for n in NAMES])


def extract_development(trial):
    def walk(value):
        if isinstance(value, dict):
            if "question" in value and "features" in value:
                yield value
            else:
                for item in value.values():
                    yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)
    rows = {}
    for row in walk(trial.get("development", [])):
        q = row["question"]
        if "expected" not in row and "expected_doc_id" not in row:
            continue
        normalized = {"question": q, "expected": row.get("expected", row.get("expected_doc_id")),
                      "selected": row.get("selected"), "features": vector(row["features"]).tolist()}
        if q in rows:
            require(rows[q] == normalized, "Inconsistent development records")
        rows[q] = normalized
    result = list(rows.values())
    require(len(result) == 30, "Expected all 30 original development feature records; do not reconstruct them from golden answers")
    require(sum(r["expected"] is not None for r in result) == 18, "Development labels differ")
    return result


def fit_parameters(x, rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.array([r["expected"] is not None and r["expected"] == r["selected"] for r in rows], dtype=int)
    def pipeline():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(pipeline(), x, y, cv=fold, method="predict_proba")[:, 1]
    cuts = sorted(set(map(float, oof)))
    thresholds = [0.0, *[(a+b)/2 for a,b in zip(cuts, cuts[1:])], 1.0]
    supported = np.array([r["expected"] is not None for r in rows])
    def metric(t):
        accepted = oof >= t
        correct = int((accepted & (y == 1)).sum())
        wrong = int((accepted & supported & (y == 0)).sum())
        refused = int((~accepted & ~supported).sum())
        balanced = (correct / supported.sum() + refused / (~supported).sum()) / 2
        return dict(threshold=float(t), correct=correct, wrong=wrong, unsupported_refused=refused, balanced_rate=float(balanced))
    sweep = [metric(t) for t in thresholds]
    best = max(sweep, key=lambda r: (r["balanced_rate"], -r["wrong"], r["unsupported_refused"], r["threshold"]))
    fitted = pipeline().fit(x, y)
    scaler, classifier = fitted.steps[0][1], fitted.steps[1][1]
    params = dict(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                  coefficients=classifier.coef_.reshape(-1).tolist(), intercept=float(classifier.intercept_[0]))
    return params, best, sweep


def compare_fit(x, rows, model):
    params, best, sweep = fit_parameters(x, rows)
    for key in ("scaler_mean", "scaler_scale", "coefficients", "intercept"):
        old = model[key]
        if isinstance(old, dict):
            old = vector(old)
        require(np.allclose(np.asarray(params[key]).reshape(-1), np.asarray(old).reshape(-1), atol=ATOL, rtol=ATOL), f"Development training replay differs: {key}")
    require(abs(best["threshold"] - model["threshold"]) <= ATOL, "Development threshold replay differs")
    return best, sweep


def reconstruct(index, trial, golden, oos):
    require(tuple(trial["feature_names"]) == NAMES, "Unexpected recorded feature order")
    dev = extract_development(trial)
    normalize = lambda q: " ".join(q.casefold().split())
    assessment_questions = {normalize(r["question"]) for r in [*golden, *oos]}
    require(not assessment_questions.intersection(normalize(r["question"]) for r in dev), "Development overlaps assessment")
    extractor = FeatureExtractor(index)
    observations = []
    for i, row in enumerate(dev, 1):
        chosen, expanded, variants = extractor.measure(row["question"])
        require(chosen == row["selected"], f"Development retrieval differs at row {i}")
        observations.append(variants)
        print(f"Development feature replay {i}/30", flush=True)
    reference = np.array([r["features"] for r in dev])
    modes = {}
    for j, name in enumerate(NAMES):
        errors = {k: max(abs(o[name][k] - reference[i, j]) for i, o in enumerate(observations))
                  for k in observations[0][name]}
        best = min(errors, key=errors.get)
        require(errors[best] <= ATOL, f"Feature definition cannot be reproduced: {name}; errors={errors}")
        modes[name] = best
        print(f"{name}: {best}; max difference={errors[best]:.8g}")
    x = np.array([[o[n][modes[n]] for n in NAMES] for o in observations])
    model = {k: trial[k] for k in ("feature_names", "coefficients", "intercept", "scaler_mean", "scaler_scale", "threshold")}
    model.update(schema_version=1, modes=modes, glossary=extractor.glossary, corpus_sha256=hashlib.sha256(json.dumps(index.documents, sort_keys=True).encode()).hexdigest())
    best, sweep = compare_fit(x, dev, model)
    expected = {r["question"]: r["expected_doc_id"] for r in golden}
    expected.update({r["question"]: None for r in oos})
    records = trial["assessment"]["results"]
    require(len(records) == 24 and {r["question"] for r in records} == set(expected), "Assessment record mismatch")
    correct = wrong = refused = 0
    for i, row in enumerate(records, 1):
        q = row["question"]
        selected, expanded, values = extractor.features(q, modes)
        require(selected == row["selected"] and expanded == row["expanded_query"], f"Assessment retrieval differs at row {i}")
        require(np.allclose(values, vector(row["features"]), atol=ATOL, rtol=ATOL), f"Assessment features differ at row {i}")
        score = probability(model, values)
        require(abs(score - row["decision_score"]) <= ATOL, f"Assessment score differs at row {i}")
        accepted = bool(row["guard_permits"]) and score >= model["threshold"]
        require(accepted == row["accepted"], f"Assessment decision differs at row {i}")
        target = expected[q]
        correct += int(target is not None and accepted and selected == target)
        wrong += int(target is not None and accepted and selected != target)
        refused += int(target is None and not accepted)
        print(f"Assessment replay {i}/24", flush=True)
    require((correct, wrong, refused) == (14, 0, 8), "Recorded assessment result not reproduced")
    return model, dev, best, sweep


def permits(assistant, question, selected):
    # Called only after the existing content/security and dense similarity gates.
    if not hasattr(assistant, "_answerability"):
        path = Path(__file__).resolve().parents[1] / assistant.config["answerability_model"]
        model = json.loads(path.read_text())
        fingerprint = hashlib.sha256(json.dumps(assistant.index.documents, sort_keys=True).encode()).hexdigest()
        require(model["corpus_sha256"] == fingerprint, "Answerability corpus differs from fitted corpus")
        require(tuple(model["feature_names"]) == NAMES, "Answerability feature order differs")
        require(model["glossary"] == current_glossary(), "Operational glossary changed since fitting")
        assistant._answerability = model, FeatureExtractor(assistant.index, model["glossary"])
    model, extractor = assistant._answerability
    try:
        chosen, _, values = extractor.features(question, model["modes"])
        return chosen == selected and probability(model, values) >= model["threshold"]
    except (DecisionError, ValueError, FloatingPointError):
        return False


def reproduce():
    from app.support import PolicyIndex
    root = Path(__file__).resolve().parents[1]
    load = lambda p: json.loads((root / p).read_text())
    model = load("app/answerability_parameters.json")
    dev = load("data/partD_answerability_development.json")
    index = PolicyIndex(load("app/support_config.json"))
    require(model["glossary"] == current_glossary(), "Operational glossary changed")
    extractor = FeatureExtractor(index, model["glossary"])
    features = []
    for row in dev:
        selected, _, x = extractor.features(row["question"], model["modes"])
        require(selected == row["selected"], "Development ranking changed")
        require(np.allclose(x, row["features"], atol=ATOL, rtol=ATOL), "Development features changed")
        features.append(x)
    best, _ = compare_fit(np.array(features), dev, model)
    print(json.dumps(best, indent=2))
    print("Development fit and threshold reproduced.")
