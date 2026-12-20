# dualsparks.com

A plain reference for what runs on two DGX Sparks.

One page. One card per model. One row per **recipe** — because "tokens per second"
isn't a property of a model, it's a property of a model + quant + engine + split +
context depth, and the difference between those is often 4x.

## Build

```sh
uv run --with jinja2 python build.py          # -> out/index.html + out/style.css
uv run --with jinja2 python build.py --serve  # ...and serve on :8000
```

No framework, no database, no API at request time. The whole site is
`data/models.json` rendered through one Jinja template.

## The unit of data is the recipe

```json
{
  "quant": "UD-Q4_K_XL",
  "size_gib": 144.44,
  "engine": "llama.cpp",
  "split": "RPC layer split",
  "units": 2,
  "max_ctx": 32768,
  "prefill": [{ "ctx": 2048, "tps": 528.5 }],
  "decode":  [{ "ctx": 0, "tps": 12.98 }, { "ctx": 32768, "tps": 8.03 }],
  "ttft": [{ "ctx": 2048, "s": 1.1 }],
  "concurrent": [{ "c": 6, "ctx": 256, "tps": 210.8 }],
  "note": "free text, shown under the quant",
  "source": { "label": "NVIDIA forum, eugr, 2025-11-21", "url": "https://..." }
}
```

`source` is mandatory. A row without one doesn't get merged.

Derived at build time, never hand-written:

- `bpw` — effective bits per weight, from `size_gib` and `params_total_b`
  (override with an explicit `bpw` if the file size includes padding).
- KV cache — `kv_kib_per_token × ctx`, with `kv_kib_per_token` on the model.
- Fit — weights + KV + 4 GiB overhead against 2 × 121 GiB. `fits` / `tight`
  (>90% of the budget) / `over`.
- <4-bit flag — anything under 4.0 bpw is marked `low`; the header toggle
  hides those rows instead of dimming them.

## Hosting

GitHub repo (public) + GitHub Pages, built by `.github/workflows/pages.yml`.
`out/` is gitignored — CI builds it, so nobody can hand-edit the HTML.

1. Repo settings → Pages → Source: **GitHub Actions**.
2. Repo settings → Pages → Custom domain: `dualsparks.com` (with Actions
   publishing no `CNAME` file is needed; the setting is authoritative).
3. DNS at the registrar:

   | Type | Name | Value |
   |------|------|-------|
   | A | @ | 185.199.108.153, 185.199.109.153, 185.199.110.153, 185.199.111.153 |
   | AAAA | @ | 2606:50c0:8000::153, 2606:50c0:8001::153, 2606:50c0:8002::153, 2606:50c0:8003::153 |
   | CNAME | www | `<user>.github.io` |

4. Tick **Enforce HTTPS** once the cert provisions (up to 24h).

If the DNS is on Cloudflare, set the apex records to **DNS only** (grey cloud);
proxying them breaks GitHub's certificate issuance. Cloudflare Pages is the
drop-in alternative — same `out/` folder, per-PR preview deploys, no repo
visibility requirement.

## What's missing

- **AA scores** live in `data/aa.json` keyed by model id, one score per
  Intelligence Index version (`scores[id][version]`). AA re-scores its index
  occasionally and the numbers are not comparable across versions, so the page
  carries every version and the header selector picks one (default: `latest`).
  A model with no score on the chosen version moves to the "not scored"
  section. Wiring the refresh to the AA API needs a key (`AA_API_KEY`) and a
  `fetch_aa.py` that joins on model slug.
- **Model sizes** come from GGUF repos, so they need re-checking per quant.
  `huggingface_hub`'s file listing is the cheap way to do that.
- **Coverage** is the real gap. There are ~15 models in the 100–300B band that
  plausibly fit two Sparks and almost no published measurements for most of them.
