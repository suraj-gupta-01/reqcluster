# Handoff (2026-11-25)

Read this first when resuming. Branch `overhaul`. Everything up to `b508e02` is pushed to `origin/overhaul`; every later commit is **local only**. Push only when the user says so.

**First step when resuming:** run `git status` and `git log --oneline -12`.
- If `backend/reqcluster/runfiles.py` exists uncommitted, S2 (below) was in progress when the chat ended. Finish it and verify it before anything else: `uv run pytest -q` and `uv run pytest -q -m "acceptance or hardening"`.
- Ignore uncommitted changes in `docs/redesign/findings/exp/llm_variants.py` and `eval/drift.json` (experiment edits and an eval log). `eval/drift.json` is committed only together with a baseline refresh, which needs the user's OK.

## Rules the user set
- Root-cause fixes only. Every bug fix ships with a test that failed before the fix. Check this yourself by stashing only the fixed files: `git stash push -- <files>`, then pop at once. Never use a bare `git stash`, because parallel builders share the tree.
- Think first and review before running anything long. The user explicitly asked: "fix first, then continue" and "do a review before running".
- Commits have **no** `Co-Authored-By` trailer. Push only to `overhaul`, and only when asked. Open no PR unless asked.
- Keep UMAP. Never touch the user's own `pg` Postgres container.
- **Do not change how LLM enrichment works** (path 2). Correctness fixes around it are fine: UI counts, cache keys.
- The user has no server or VPS. Everything, including the LLM, must run locally: a 4 GB RTX 2050 laptop, Windows and Linux.
- Use agent routing per `CLAUDE.md`: scout (haiku), builder (sonnet), architect (opus). Builder specs carry a token budget (`tail`/grep, no full-file reads). Parallel builders only on disjoint files.
- If a question to the user goes unanswered for about a minute, take the recommended option.
- Goals: low latency, high speed, high accuracy, best answers, sound architecture. The user wants ARI near .95, but that is impossible on ambiguous-label sets (see the ceilings below). Say so plainly, with numbers.

## The three clustering paths
1. **Pure pipeline** (default, no LLM): MiniLM on CPU or gte on GPU, then UMAP 10-D, HDBSCAN, 5-seed co-association consensus and rescue for 20-2000 rows.
   - Boilerplate sentences (masked repeats in >= 20% of rows) are stripped before embedding. Exact duplicates are clustered once and the labels copied back.
   - The default settings are the best found (`param_sweep.py`).
2. **Pipeline + LLM enrichment** (`embedding_mode` enriched/hybrid): unchanged at the user's request. It scores below path 1 (.423/.458 vs .515), because the LLM paraphrases.
3. **LLM topics** (`clusterer="llm"`, opt-in): `discover` (topics from up to 200 rows), then `classify` (200 farthest-point rows, 20 per call), then `propagate` (logistic regression).
   - Better on small ambiguous sets (aerospace .71 vs .56, sample .72 vs .52, uav_phase2 1.0 vs .91).
   - Worse on sets with many groups (adversarial .15 vs .32, multidomain .28 vs .70), because the LLM always picks a few broad topics.

LLM plumbing:
- **Provider:** `auto` is the default, meaning local Ollama when it has the model, else mock (`GET /api/llm`).
- **Ollama calls:** `num_ctx` is sized to the prompt and `num_predict` is capped. Responses are streamed, so the timeout is an idle timeout.
- **Taxonomy output:** schema-bounded (2-40 topics). A `num_predict` cut-off is not retried, because requests are deterministic at temperature 0.

## Commits this session (local unless noted)
- **Pushed:** `805a54c` … `b508e02`. Constraint supersede, eval gates, Ward membership, consensus clustering, LLM topics.
- **`22ad869`:** boilerplate strip and dedup. Note: the app did not actually use the strip until `ccab298`.
- **`239f14f` auto provider; `ca15cf8` LLM topics sample-and-propagate (no 1000-row cap).**
- **`52ad6db` num_ctx/num_predict; `2acc6d9` streaming.**
- **`eb61e5a`:** bounded taxonomy, no retry on cut-off.
- **`65f7501`:** HANDOFF and experiments.
- **`a740f43` (audit fixes, ML):**
  - rescue radius is the 10th percentile of member similarity;
  - BERTopic c-TF-IDF idf;
  - noise-inclusive ARI/NMI/purity (old values kept as `*_clustered`);
  - strip threshold 20%;
  - an LLM single topic fills every row;
  - prompt wording back to "4 to 20".
- **`ccab298` (audit fixes, services):**
  - the run and recluster now embed the same text;
  - recluster recomputes probabilities;
  - silhouette is computed on unique rows;
  - no reuse of retired cluster ids, including id 0;
  - edits keep cluster/topic labels;
  - enrichment and dependency-explanation caches are keyed by LLM model.
- **`1502a33`:**
  - ingest keeps and preserves rows (one-column CSV, commas, `<UserName>`, quotes, UTF-16, drop warnings);
  - exports carry the attribute columns;
  - PDF uses a Unicode font;
  - the feedback export downloads correctly;
  - pages remount on a new revision;
  - the enrichment page counts only usable rows.
- **`2282e38`:** in-repo schema migrations (`schema_version`, migration 1 adds `runs.artifact` and `runs.provenance`); Unicode `lower()` on SQLite.

Tests at `2282e38`: 429 passed and 1 strict xfail (unit+api); ruff clean. Acceptance and hardening (175) were last run at `22ad869`, so re-run them.

## In progress / next, in order
0. **Done since the first version of this file:** S2 `b6c2d1a` (uuid run files), S4 `142e055` (provenance), S3 `3bc80a6` (edits guarded in the transaction). Tests at `3bc80a6`: unit+api 434 + 1 strict xfail, acceptance+hardening 176, ruff, frontend lint and build all pass. Items 1-3 below are DONE.
   **DONE 2026-11-25, `4dc7ddb`: float-noise instability.** Read `docs/redesign/findings/consensus_stability.md`.
   - Root cause: UMAP is chaotic (1e-7 input noise gives an unrelated seeded layout), and 5 consensus runs left the result in one of two modes. Rounding embeddings does not help (`exp/stability.py`).
   - Fix: 20 consensus runs; the extra runs compute the 10-D layout only, at 100 epochs, on one shared kNN graph (bit-identical to UMAP's own). Over 9 sets x 20 draws: mean ARI .469 -> .473, p10 .439 -> .458, agreement .792 -> .846.
   - Latency: multidomain 13.6 -> 10.5 s, adversarial 6.6 -> 5.1 s, promise cluster step 11.0 -> 12.3 s.
   - API smoke (seed 0): aerospace .514, sample .463 (was .295), stress_600 .915, adversarial .416. Tests: unit+api 438 + 1 xfail, acceptance+hardening 176, ruff clean.
   - Bit-identical runs across machines are impossible with UMAP. The fix narrows the spread; it does not remove it.
1. **S2, run files** (a builder was running when the chat ended):
   - A new module `backend/reqcluster/runfiles.py` stores each run under a uuid file name in `runs.artifact` (write before commit, `os.replace`).
   - `sessions.delete` unlinks only the names it read in the same transaction.
   - A startup `gc()` removes unreferenced `*.npz` and `*.tmp` files.
   - All readers use `runfiles.load(run.artifact)`.
   - Fixes a demonstrated bug: deleting session A deleted session B's file, because SQLite reuses ids.
2. **S3, edits checked inside the write transaction:**
   - Add `claim_session(s, run)` in `services/assignments.py`, called first in `reassign` and in `feedback.review`. It locks the session row, verifies `current_run_id == run.id` (raising `Stale` if not), and refuses if a cluster/recluster job is queued or running (`Conflict`).
   - Remove `feedback._check_idle`.
   - Tests: an edit racing a job start gives Conflict; one racing a finished job gives Stale.
3. **S4, provenance:**
   - Add `texts.TEXT_VERSION = "1"`, plus `TAXONOMY_PROMPT_VERSION` and `CLASSIFY_PROMPT_VERSION` constants in `llm/topics.py`.
   - Add `clustering.current_provenance()`: embedding model, revision, device and backend; text version; package version; library versions; and the LLM provider, model and prompts for `llm` runs.
   - Store it in `runs.provenance`.
   - `run_embeddings` warns when the revision or text version differs.
4. **Re-measure end to end in the real app path** (`audit_check.py`, `prod_check.py`), because `ccab298` changed what base mode embeds. Then run the eval fast suite: `CUDA_VISIBLE_DEVICES="" uv run python -m eval run --model real --suite fast`. Refreshing the baselines needs the user's OK.
5. **Fast local LLM on 4 GB.** Measured 2026-11-25 with `exp/llm_speed.py` and scratchpad probes; a bench `ollama serve` ran on :11435.
   - **Speed:** qwen3.5:4b generates 3.3-3.6 tok/s, so one classify call (236 tokens) takes about 70 s. qwen3.5:2b (Q8_0) does 4.6 tok/s and is not faster per call, because it prints pretty JSON: 442 tokens.
   - **No effect:** `OLLAMA_FLASH_ATTENTION=1` with KV q8_0; `format` schema, json or none; num_ctx 4096-16384; and forcing all layers onto the GPU (`num_gpu: 99`, 33/33 layers, 2.5 GB). Ollama 0.40.16 by default puts only 21/33 layers on the GPU, but that is not the bottleneck either.
   - **Bottleneck (root cause, host-level):** the RTX 2050 stays in pstate P5 with its memory clock at 780 MHz for every CUDA program (supported: 375/780/5486/7001 MHz).
     - A torch device-to-device copy measures 9.6 GB/s, against 112 GB/s spec.
     - Decode is bandwidth-bound: 2.5 GB of weights / 9.6 GB/s is about 3.8 tok/s, which matches the measured speed for both qwen3.5:4b and qwen3:4b.
     - Prompt processing is compute-bound and fast (1,000-2,200 tok/s).
     - Not the cause: the ACPI platform profile (`performance` changed nothing; restored to `quiet`), offload, flags, format, ctx, or the model architecture.
     - Remaining suspects need root, so they are for the user to try. Lock memory clocks with `sudo nvidia-smi -lmc 7001` (undo: `-rmc`). Check the laptop vendor's dGPU/TGP mode (EC or WMI, nvidia-powerd is active). Check the driver (620.70.06).
   - **qwen3.5:2b quality** on aerospace: 39 topics, ARI .145 (vs .663 for 4b). Rejected.
   - **qwen3:4b** (pulled, benchmark only) at the same 3.8 tok/s needs 36 s per classify call vs 70 s, because it writes 136 tokens vs 236. Its LLM-topics ARI is not measured yet.
   - **Next:** once the memory clock is fixed, re-run `exp/llm_speed.py speed`, then `quality` for qwen3.5:4b and qwen3:4b. Do not change the default model without the user's OK (it changes enrichment).
6. **V6, LLM-guided UMAP**, for path 3. This is the best design found:
   - Offline result (`combine_llm.py`, 6 sets x 5 seeds, cached LLM labels): mean ARI .675 vs pipeline .556 vs LLM-only .627. Aerospace .774, sample .836, worst set −.016 (uav_phase2).
   - Mechanism: `umap.UMAP(...).fit_transform(U, y=L_u)` with `target_weight=0.2` in each consensus seed run, then the production consensus.
   - **Risk:** with random LLM labels aerospace fell from .557 to .156. Add a safeguard before shipping: keep an LLM label only where most of its kNN neighbours share it (others get y=-1), and skip guidance when ARI(L, pipeline) is very low.
   - Then run the holdout with `docs/redesign/findings/exp/combine_holdout.py` (multidomain, promise, dependency_gold, uav_fms_2k; real LLM calls, about 1 h). It is tested and works; a dry run passed.
   - **Adopt only if,** over all 10 sets, mean ARI rises by at least .02 and no set drops more than .03. Then ship it as the `clusterer="llm"` implementation: `pipeline.run(..., prior=...)` replaces `relabel`.
7. **Known open bugs:**
   - Heavily duplicated topics with fewer than `mcs` distinct texts merge into another cluster. There is a strict xfail test in `tests/unit/test_pipeline.py`. The "keep min_samples copies" fix dropped stress_600 from .92 to .33, so it needs a different design.
   - The PDF has no CJK glyphs (DejaVu has none). Noto CJK cannot fix it: ReportLab rejects CFF fonts ("postscript outlines are not supported"). A fix needs a TrueType-outline CJK font (Windows `msyh.ttc`/`simsun.ttc`, Linux `wqy-zenhei`) plus per-run font fallback.
   - The architecture limit is one process per database (job sweep). Documented in README (`d40b120`).
8. **Backlog:**
   - a browser click-through of LLM topics and the new UI states;
   - the PDF 25-per-cluster cap (by design: "... and N more");
   - report finding #12 (by design).

## Key evidence (do not re-derive)
- **Supervised ceilings (`ceiling_features.py`, 5-fold logistic regression):** aerospace .54-.60, bit_control .34-.40, sample .63-.69, promise .67-.71, adversarial .72-.77, multidomain .78-.83. The uav sets, stress_600 and dependency_gold are about 1.0.
- **Error analysis (`docs/redesign/findings/error_analysis.md`):**
  - Remaining errors are mostly debatable gold labels: e.g. "safe mode after watchdog timeouts" is labelled Control, and "TLS 1.3" is labelled Communication.
  - Granularity mismatches are dependency_gold (25 clusters vs 5 gold groups) and promise (24 vs 12).
- **Rejected, with scripts in `docs/redesign/findings/exp/`:**
  - target-k; gte on CPU; enriched text; the instruction-tuned Qwen3 embedder (`qwen3i_prod.py`: .502 vs .531); typo repair;
  - feedback propagation (precision .07-.47); UMAP/HDBSCAN parameter sweep;
  - LLM prompt variants (`llm_variants.py`: "4 to 40" .480, "about K" .463, 3-list merge worse, vs "4 to 20" .506);
  - ClusterLLM-style cut (V7) and boundary correction (V8) with proxy judges.
- **Literature checked:** ClusterLLM, Viswanathan et al. 2024 (keyphrases, constraints, boundary correction), TnT-LLM, k-LLMmeans. No published unsupervised ARI exists for PROMISE NFR; even its human annotators reached only κ .62.
- **Notes:**
  - The headroom proxy compresses tool output (it drops stopwords). Do not mistake that for data damage.
  - `pkill -f <pattern>` kills your own shell when the pattern is in the command line. Kill by PID.

## Environment notes
- **Headroom token-saving proxy** v0.43.1: systemd user service `headroom.service` on `127.0.0.1:8787`, telemetry off.
  - `~/.claude/settings.json` sets `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` and `ENABLE_TOOL_SEARCH=true`. Check it with `headroom doctor`.
  - `/rc` is unavailable while routed through it. To undo, remove those two env keys.
- **Ollama:** models `qwen3.5:4b` (default), `qwen3.5:2b`, `gemma4:e4b`. Start with `ollama serve`. `ollama ps` shows the CPU/GPU split.
- **Docker** bridge networking is broken on this host (likely ufw). Use `--network host`.
- **UI checks:** puppeteer-core plus the Chrome binary at `~/.cache/ms-playwright/chromium_headless_shell-1248/`. Start the app with `REQCLUSTER_HOME=<tmp> REQCLUSTER_EMBEDDING_DEVICE=cpu uv run python scripts/dev.py --no-browser`.
- **Experiment caches** are in `var/cache/gate/`:
  - embeddings: `emb_<model>_prod_<ds>_*.npy`;
  - LLM labels: `llm_topics/`;
  - result jsonl files per experiment.
