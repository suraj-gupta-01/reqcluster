# Handoff (2026-11-30)

## Latest state (read first)
- **Branches:** `main` == `overhaul` on GitHub. The user approved pushing `main` directly for this session. Default rule otherwise: push only when told.
- **Docs:** `explanation.md` at the repo root explains everything: architecture, decisions with evidence, every tab, file map, measurement method and results. Its 15 Mermaid diagrams all render.
- **E2E suites:**
  - `uv run python scripts/e2e_api.py [--llm]` runs a real server on all endpoints and exports, reporting ARI and latency per set. 10 sets, 0 failures.
  - `cd frontend && npm run e2e:install && npm run e2e` (with the app running) clicks all 12 tabs and every action in a browser. 17/17 pass.
- **Legacy `main` (87c6991) vs now, end to end:** mean ARI .420 -> .522, noise 9.6% -> 4.3% (see "Key evidence").
- **Fixed this session:**
  - the 20-run consensus (UMAP float chaos);
  - duplicated small topics;
  - jobs whose outcome cannot be stored no longer hang;
  - `.env` lines with an `export` prefix;
  - a graph read racing a session delete (500 -> 404, found by CI);
  - the LLM-topics UI label.
- **External review** (pasted by the user): every claim was checked. Most were wrong or describe deliberate design; the real ones are fixed in `a2753a1`.
- **Host notes:**
  - A Claude session on 2026-11-27 ran `rm -rf ~/.cache/huggingface ~/.cache/ms-playwright` to free disk space. MiniLM was re-downloaded, and the e2e browser now lives in `frontend/e2e/.browsers` (git-ignored).
  - Slow LLM = stuck `nvidia-powerd`. Fix: `sudo systemctl restart nvidia-powerd`.
- **Open:**
  - CJK PDF font (needs `wqy-zenhei` or `msyh.ttc`).
  - Session delete is not in the UI (the API has it).
  - Model upgrades need a bigger GPU (see explanation.md §4, and the chat answer on models).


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
5. **Fast local LLM on 4 GB: SOLVED 2026-11-25 (host fix, no code change).**
   - **Root cause:** a stuck `nvidia-powerd` (HP Victus 15-fa1xxx, Dynamic Boost) held the RTX 2050 in P5 under a software power cap (about 3-18 W, memory at 780 MHz, 9.6 GB/s copy bandwidth).
   - **Fix:** `sudo systemctl restart nvidia-powerd`. After it, the GPU runs at P0 with memory at 7001 MHz (104.6 GB/s) in every platform profile, including `quiet`. The power profile and the `nvidia-smi -lmc` clock lock are not needed.
   - **LLM-topics path, aerospace, qwen3.5:4b:** classify call 72 s -> 11.8 s, discover 86 s -> 20 s, total about 6 min -> 67 s. ARI unchanged at .663.
   - **Rejected:** qwen3:4b (ARI .462, not faster; removed). qwen3.5:2b (ARI .145). Flash-attention / q8 KV, `format`, num_ctx and `num_gpu` change nothing.
   - **If LLM calls are slow again** (for example after suspend), restart nvidia-powerd and check with `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv` under load (expect P0 and 7001 MHz).
6. **V6, LLM-guided UMAP: REJECTED 2026-11-25** (`exp/combine_v6.py`, re-measured on the 20-run consensus; 10 sets: the 6 cached plus 4 holdout sets labelled with real qwen3.5:4b calls).
   - **V6 tw0.2:** mean .551 vs V0 .521, but promise -.186 and multidomain -.156. The LLM's few broad topics override fine groups.
   - **V6s (safeguard):** keep a label only if at least half of its 10 neighbours share it; skip if ARI(L, V0) < .1. Mean .539 (+.018, rule needs +.02), worst uav_fms_2k -.025. Safe under random labels (it equals V0), but it misses the rule and costs about 15 min of LLM calls per run on this GPU.
   - Do not re-tune on these sets: the holdout is now spent. `clusterer="llm"` stays as it is (discover/classify/propagate).
7. **Known open bugs:**
   - FIXED `de7676b`: heavily duplicated topics with fewer than `mcs` distinct texts (post-pass `cluster.duplicate_groups`; gate: mean ARI unchanged, worst set -.0005).
   - The PDF has no CJK glyphs (DejaVu has none). Noto CJK cannot fix it: ReportLab rejects CFF fonts ("postscript outlines are not supported"). A fix needs a TrueType-outline CJK font (Windows `msyh.ttc`/`simsun.ttc`, Linux `wqy-zenhei`) plus per-run font fallback.
   - The architecture limit is one process per database (job sweep). Documented in README (`d40b120`).
8. **Backlog:**
   - a browser click-through of LLM topics and the new UI states;
   - the PDF 25-per-cluster cap (by design: "... and N more");
   - report finding #12 (by design).

## Key evidence (do not re-derive)
- **Legacy `main` (87c6991) vs `overhaul`, end to end, 2026-11-30.** Each app used its own text prep, MiniLM on CPU and seed 42, on 10 sets.
  - Mean ARI .420 -> .522 (+.10). Noise 9.6% -> 4.3%.
  - Gains: stress_600 .488 -> .915, sample .237 -> .508, uav_phase2 .701 -> .908, aerospace .411 -> .498, multidomain .656 -> .716, adversarial .320 -> .360.
  - Losses (granularity sets): uav_fms_2k .992 -> .960, dependency_gold .176 -> .147, promise .069 -> .051, bit_control .154 -> .152.
  - Time per set is +2-24 s (20-run consensus); stress_600 is 12.9 s -> 2.4 s.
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
