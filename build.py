#!/usr/bin/env python3
"""Generate the dualsparks.com static site from data/models.json.

    uv run --with jinja2 python build.py           # writes out/index.html
    uv run --with jinja2 python build.py --serve   # ...and serves it on :8000

The site is deliberately dumb: JSON in, HTML out. No database, no API, no
build step beyond this file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "models.json"
OUT = ROOT / "out"

# ---- hardware budget -------------------------------------------------------
# 2 x DGX Spark (GB10). The OS reports ~121 GiB of unified memory per unit.
VRAM_GIB_PER_UNIT = 121.0
OVERHEAD_GIB = 4.0        # CUDA context + workspace + allocator slack
TIGHT_FRACTION = 0.90     # above this share of usable memory, call it tight
LOW_QUANT_BPW = 4.0       # rows below this start dimmed


def usable_gib(units: int) -> float:
    return units * VRAM_GIB_PER_UNIT - OVERHEAD_GIB


def bits_per_weight(size_gib: float, params_b: float) -> float:
    """Effective bpw, from the file size on disk."""
    return size_gib * (2 ** 30) * 8 / (params_b * 1e9)


def kv_gib(kib_per_token: float | None, ctx: int) -> float:
    if not kib_per_token:
        return 0.0
    return kib_per_token * ctx / 1024 / 1024


def fmt_ctx(n: int) -> str:
    """Context lengths are exact on purpose: 32,768 is not 33k."""
    if n >= 1_000_000:
        return f"{n / 1_048_576:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{n:,}"


def fmt_num(v) -> str:
    if v is None:
        return "—"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.1f}"


VERDICT_LABEL = {
    "fits": "fits",
    "tight": "tight",
    "over": "over",
    "unknown": "?",
}


def peak_decode(recipe: dict) -> float:
    return max((p["tps"] for p in recipe.get("decode") or []), default=-1)


def source_key(recipe: dict) -> str:
    label = (recipe.get("source") or {}).get("label", "")
    return label.split(",")[0].strip() or "unknown"


def recipe_key(model_id: str, recipe: dict) -> str:
    return f'{model_id}|{source_key(recipe)}|{recipe.get("quant", "")}'


def best_per_source(recipes: list[dict]) -> list[dict]:
    """One row per source per quant: the fastest run of that configuration.

    A quant is a configuration; repeated tuning runs of the same quant from
    the same source collapse into one. Different quants stay separate, which
    is the whole point for a model like Qwen3.8-Flash-Next where velo ships
    an EXL3 pack and an FP4-Local pack at very different speeds.
    """
    best: dict[str, tuple[float, dict]] = {}
    for r in recipes:
        key = f'{source_key(r)}|{r.get("quant", "")}'
        score = peak_decode(r)
        if key not in best or score > best[key][0]:
            best[key] = (score, r)
    return sorted((v[1] for v in best.values()), key=lambda r: -peak_decode(r))


def ledger_paths() -> list[Path]:
    """Every data/*.json except the curated file and the join tables."""
    skip = {"models.json", "aa.json", "workloads.json", "opus.json"}
    return sorted(p for p in (ROOT / "data").glob("*.json") if p.name not in skip)


def merge_ledgers(data: dict) -> None:
    entries = []
    for path in ledger_paths():
        entries.extend(json.loads(path.read_text())["models"])

    by_id = {m["id"]: m for m in data["models"]}

    def fill(existing: dict, incoming: dict) -> None:
        for key, value in incoming.items():
            if key == "recipes":
                continue
            # Treat a null as "not stated", so a later file can fill it in.
            # setdefault() alone would let the first file's null win.
            if existing.get(key) is None:
                existing[key] = value
        existing.setdefault("recipes", []).extend(incoming.get("recipes", []))

    # Full definitions first. A file that only adds recipes to an existing
    # model can be merged in any order, but if it landed first it would
    # otherwise create a nameless stub and hide the real card.
    for m in entries:
        if not m.get("name"):
            continue
        existing = by_id.get(m["id"])
        if existing is None:
            data["models"].append(m)
            by_id[m["id"]] = m
            continue
        fill(existing, m)

    # Then the recipe-only additions.
    for m in entries:
        if m.get("name"):
            continue
        existing = by_id.get(m["id"])
        if existing is not None:
            existing.setdefault("recipes", []).extend(m.get("recipes", []))


def validate(data: dict) -> None:
    """A row without a source doesn't belong on the site, so it fails the build."""
    problems = []
    for m in data["models"]:
        if not m.get("name"):
            problems.append(f'{m["id"]}: model has no name (recipe-only entry with no matching model)')
            continue
        for r in m.get("recipes", []):
            src = r.get("source") or {}
            quant = r.get("quant", "?")
            if not src.get("url") or not src.get("label"):
                problems.append(f'{m["id"]}: "{quant}" has no source')
            if r.get("size_gib") is None and not r.get("bpw"):
                problems.append(f'{m["id"]}: "{quant}" has neither size_gib nor bpw')
    if problems:
        sys.exit("data is invalid:\n  " + "\n  ".join(problems))


def prepare(model: dict) -> dict:
    params = model.get("params_total_b")
    ngram = model.get("params_ngram_b")
    kv_kib = model.get("kv_kib_per_token")

    wl_path = ROOT / "data" / "workloads.json"
    workloads = json.loads(wl_path.read_text()) if wl_path.exists() else {}

    recipes = []
    for r in model.get("recipes", []):
        size = r.get("size_gib")
        units = r.get("units", 2)
        ctx = r.get("max_ctx") or 0
        kv = kv_gib(kv_kib, ctx)
        total = (size or 0) + kv + OVERHEAD_GIB
        cap = usable_gib(units)

        if size is None:
            verdict = "unknown"
        elif total > cap:
            verdict = "over"
        elif total > cap * TIGHT_FRACTION:
            verdict = "tight"
        else:
            verdict = "fits"

        if r.get("bpw"):
            bpw = r["bpw"]
        elif size and params:
            bpw = bits_per_weight(size, params)
        else:
            bpw = None
        # Round before deciding whether to dim, so the badge and the row
        # agree: 3.9992 is displayed as 4.0 and should not be dimmed.
        bpw = round(bpw, 1) if bpw else None

        prefill = sorted(r.get("prefill") or [], key=lambda p: p["ctx"])
        decode = sorted(r.get("decode") or [], key=lambda p: p["ctx"])
        conc = sorted(r.get("concurrent") or [], key=lambda p: p["ctx"])
        workload = workloads.get(recipe_key(model["id"], r)) or {}

        recipes.append({
            **r,
            "units": units,
            "kv_gib": round(kv, 1),
            "total_gib": round(total, 1),
            "verdict": verdict,
            "verdict_label": VERDICT_LABEL[verdict],
            "bpw": bpw,
            "low": bool(bpw and bpw < LOW_QUANT_BPW),
            "ctx_label": fmt_ctx(ctx) if ctx else "—",
            # One number per cell: the best measured value, not the curve.
            "code": workload.get("code"),
            "prose": workload.get("prose"),
            # Single-request decode is the shallowest depth measured, not the
            # max across depths: velo's spec-decode curves rise with context,
            # and taking the peak would report a deep-context number as the
            # headline.
            "decode_best": decode[0]["tps"] if decode else None,
            "prefill_best": max((p["tps"] for p in prefill), default=None),
            "conc_best": max(conc, key=lambda c: c["c"]) if conc else None,
        })

    recipes = best_per_source(recipes)
    # Order rows by the number shown in the Decode column (code when known),
    # so the list reads high-to-low.
    recipes.sort(key=lambda r: -((r["code"] or r["decode_best"]) or 0))
    decodes = [r["code"] or r["decode_best"] for r in recipes if (r["code"] or r["decode_best"])]
    prefills = [r["prefill_best"] for r in recipes if r["prefill_best"]]
    ctxs = [r["max_ctx"] for r in recipes if r.get("max_ctx")]
    sizes = [r["size_gib"] for r in recipes if r.get("size_gib")]
    aa = model.get("aa") or {}

    # N-gram tables (Engram, lookup tables) are parameters that cost memory but
    # not per-token compute, so the card separates them from the rest.
    core = round(params - ngram, 1) if (params and ngram) else None

    return {
        **model,
        "aa": aa,
        "recipes": recipes,
        "params_core_b": core,
        "best_decode": max(decodes) if decodes else None,
        "best_prefill": max(prefills) if prefills else None,
        "max_ctx": max(ctxs) if ctxs else None,
        "max_size": max(sizes) if sizes else None,
        "one_unit": any(r["units"] == 1 and r["verdict"] == "fits" for r in recipes),
        "search_key": model["name"].lower(),
    }


def build() -> Path:
    data = json.loads(DATA_PATH.read_text())

    merge_ledgers(data)

    # Optional join: scores scraped from Artificial Analysis live in
    # data/aa.json, keyed by model id, with one score per Intelligence Index
    # version (AA re-scores the models when the index changes, and the scores
    # are not comparable across versions). Runs after the ledgers so their
    # models get scores too.
    aa_path = ROOT / "data" / "aa.json"
    aa_versions: list[str] = []
    aa_latest: str | None = None
    if aa_path.exists():
        raw = json.loads(aa_path.read_text())
        aa_versions = list(raw.get("versions") or [])
        aa_latest = raw.get("latest") or (aa_versions[0] if aa_versions else None)
        scores_by_model = raw.get("scores") or {}
        urls = raw.get("urls") or {}
        for m in data["models"]:
            aa = m.setdefault("aa", {})
            if not aa.get("url") and urls.get(m["id"]):
                aa["url"] = urls[m["id"]]
            scores = dict(scores_by_model.get(m["id"], {}))
            # Older ledgers carried one score + index_version inline; fold it
            # into the per-version map rather than dropping it.
            legacy = aa.get("intelligence")
            if legacy is not None:
                ver = aa.get("index_version") or "v5.0.2"
                scores.setdefault(ver, legacy)
                if ver not in aa_versions:
                    aa_versions.append(ver)
            aa["scores"] = scores
            # The headline score is whatever the latest index says, even when
            # the model has not been re-scored on it (None -> unscored section).
            aa["intelligence"] = scores.get(aa_latest) if aa_latest else None

    opus_path = ROOT / "data" / "opus.json"
    if opus_path.exists():
        opus_labels = json.loads(opus_path.read_text()).get("labels") or {}
        for m in data["models"]:
            m["opus_equivalence"] = opus_labels.get(m["id"])

    validate(data)

    units = data["hardware"]["units"]
    models = [prepare(m) for m in data["models"]]

    # AA re-scores models against a new index every so often and marks the rest
    # N/A. A missing score is a gap in AA's coverage, not a verdict, so those
    # models get their own section rather than being ranked last.
    scored = [m for m in models if m["aa"].get("intelligence") is not None]
    unscored = [m for m in models if m["aa"].get("intelligence") is None]
    scored.sort(key=lambda m: (-m["aa"]["intelligence"], -(m["best_decode"] or 0), m["name"].lower()))
    unscored.sort(key=lambda m: (-(m["best_decode"] or 0), m["name"].lower()))

    env = Environment(
        loader=FileSystemLoader(ROOT / "templates"),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["ctx"] = fmt_ctx
    env.filters["num"] = fmt_num

    n_recipes = sum(len(m["recipes"]) for m in models)
    n_low = sum(1 for m in models for r in m["recipes"] if r["low"])

    OUT.mkdir(exist_ok=True)
    html = env.get_template("index.html.j2").render(
        scored=scored,
        unscored=unscored,
        hardware=data["hardware"],
        generated=data.get("generated"),
        usable=usable_gib(units),
        total_gib=usable_gib(units) + OVERHEAD_GIB,
        low_threshold=LOW_QUANT_BPW,
        n_models=len(models),
        n_recipes=n_recipes,
        n_low=n_low,
        aa_versions=aa_versions,
        aa_latest=aa_latest,
    )
    (OUT / "index.html").write_text(html)
    shutil.copy(ROOT / "static" / "style.css", OUT / "style.css")

    print(f"wrote {OUT / 'index.html'}: {len(models)} models, {n_recipes} recipes, {n_low} dimmed")
    return OUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="serve out/ on :8000 after building")
    args = ap.parse_args()

    out = build()
    if args.serve:
        import http.server
        import functools

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
        print("serving on http://localhost:8000")
        http.server.ThreadingHTTPServer(("", 8000), handler).serve_forever()


if __name__ == "__main__":
    main()
