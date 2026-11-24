# Handoff (2026-11-24)

Read this first when resuming. The branch is `overhaul`; it is pushed to `origin/overhaul`. Then read `docs/redesign/README.md` (status) and `docs/system-test-and-debug.md` (the latest external review with experiments).

## Rules the user set
- Root-cause fixes only. Never a workaround. Every bug fix ships with a test that failed before the fix.
- Commits have **no** `Co-Authored-By` trailer. Push only to `overhaul`, and only when the user asks. Open no PR unless asked.
- Keep UMAP. Do not swap the reducer.
- Never touch the user's own `pg` Postgres container.
- Agent routing per `CLAUDE.md`, **actually used**: scout (haiku), builder (sonnet), architect (opus). Builder specs carry a token budget (pipe output through `tail`/grep, no full-file reads, no exploration).
- If a question to the user goes unanswered for about a minute, take the recommended option and continue.

## State (2026-11-24, evening)
Everything up to `b508e02` is pushed to `origin/overhaul`. Later commits are local only.

Three clustering paths:
1. **Pure pipeline** (default): embeddings, UMAP, HDBSCAN, 5-seed consensus for 20-2000 rows. Templated boilerplate sentences are stripped before embedding, and exact duplicates are clustered once (`22ad869`; uav_fms_stress_600 ARI .37 -> .92).
2. **Pipeline + LLM enrichment** (`embedding_mode` enriched/hybrid): unchanged by user request. Scores below path 1 (mean ARI .423/.458 vs .515), because the LLM mostly paraphrases.
3. **LLM topics** (`clusterer="llm"`, opt-in, `b508e02`, `ca15cf8`): the LLM proposes topics from up to 200 rows and classifies 200 spread-sampled rows. A logistic regression on the embeddings labels the rest and any rows the LLM missed. Better than path 1 on small sets with ambiguous themes (sample .72 vs .52, aerospace .71 vs .56, uav_phase2 1.0 vs .91). Worse on sets with many groups (adversarial .15 vs .32, multidomain .28 vs .70).

LLM plumbing: the `auto` provider is the default and uses local Ollama when it has the model, else mock (`239f14f`, `GET /api/llm`). Ollama requests size `num_ctx` to the prompt and cap `num_predict` (`52ad6db`). Responses are streamed, so the timeout is an idle timeout (`2acc6d9`).

Rejected this session, with scripts in `docs/redesign/findings/exp/`:
- instruction-tuned Qwen3 embedder (`qwen3i_prod.py`): mean .502 vs .531;
- corpus typo repair (`typo_fix.py`);
- propagating feedback corrections to neighbours (`feedback_sim.py`): precision .07-.47;
- UMAP/HDBSCAN settings (`param_sweep.py`): no setting beats the defaults with both embedders.

Supervised ceilings (`ceiling_features.py`): aerospace, bit_control, sample and promise top out at ARI .4-.7, because their gold labels are ambiguous.

Tests: unit+api 402, acceptance+hardening 175 (at `22ad869`), all pass; ruff clean.

## Open work (priority order)
1. **Accuracy, next levers** (test on all labelled sets and several seeds, never tuned on one):
   - ~~Target cluster count `k`~~ tested 2026-11-24, **rejected**: Ward on x10 cut at the true k gives mean ARI gte .383 -> .413, MiniLM .374 -> .382, but wins only 10/16 model x set pairs (stress_600 .568 -> .459), and that is with an oracle k. Average-linkage on co-association collapses (ARI 0 on 2 sets). Ward on full embeddings is .93 on stress_600 but .735 vs .88 on the large sets. Data: `var/cache/gate/small_accuracy_k*.jsonl`.
   - ~~gte on CPU~~ **rejected**: 7.9 texts/s vs MiniLM 77 on CPU for +.009 mean ARI. MiniLM stays the CPU default.
   - ~~Enriched/hybrid text via the LLM~~ tested 2026-11-24, **rejected**: qwen3.5:4b (Ollama), MiniLM, seeds 0-9 on aerospace, bit_control, sample, uav_fms_phase2_audit. Mean ARI base .515, enriched .423, hybrid .458; enriched loses on all 4 sets and doubles noise. Hybrid gains only on bit_control (+.014) and uav_phase2 (+.021), within seed spread. The LLM output is mostly paraphrase (length x1.31) and costs ~15 s per requirement. Script: `docs/redesign/findings/exp/enriched_accuracy.py` (LLM cache `var/cache/gate/enriched_<name>.json`).
   - Eval baselines are still the pre-consensus values. Re-baseline only when the user agrees.
   - **LLM topics, open:** the taxonomy prompt still caps at "4 to 20" topics. The variants experiment `llm_variants.py` (base / khint = about K pipeline clusters / consol / q2b / nocap) is partial in `var/cache/gate/llm_variants.jsonl`. consol loses on 3 of 4 small sets. khint on multidomain took over 20 min, cause under investigation.
2. **Report findings still open:** #4 (the PDF caps listings at 25; CSV is complete), #12 (active learning ranks by margin: intended), architecture items 1-9 (provenance snapshot, artifact freshness, single-process job runner, separate SQL/npz lifecycles, no schema migration).
3. ~~**Frontend:** browser click-through of the action buttons~~ done 2026-11-24 (puppeteer): accept/reject suggestion, move requirement, export download, feedback, recluster all pass with no console or API errors. A stale suggestion disables both Accept and Reject; that is by design (the backend returns 409 Stale, an API test covers it).

## Environment notes
- **Headroom** token-saving proxy, v0.43.1 (`uv tool`), runs as the systemd user service `headroom.service` on `127.0.0.1:8787`, with telemetry off.
  - Claude Code routes through it via `~/.claude/settings.json`, which sets `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` and `ENABLE_TOOL_SEARCH=true`.
  - Check it with `headroom doctor`.
  - Remote Control (`/rc`) is unavailable while routed.
  - To undo, remove those two env keys.
- Docker bridge networking on this host is broken (likely ufw). Build and run with `--network host`.
- The system clock was fixed with `timedatectl set-local-rtc 1`. NTP still does not sync.
- UI check script: puppeteer-core, plus the Chrome binary at `~/.cache/ms-playwright/chromium_headless_shell-1248/`. Start the app with `REQCLUSTER_HOME=<tmp> REQCLUSTER_EMBEDDING_DEVICE=cpu uv run python scripts/dev.py --no-browser`.
