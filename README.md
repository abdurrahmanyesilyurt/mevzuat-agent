# mevzuat-agent

[![ci](https://github.com/abdurrahmanyesilyurt/mevzuat-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/abdurrahmanyesilyurt/mevzuat-agent/actions/workflows/ci.yml)

**A long-running agent that audits a company against Turkish legislation and writes a cited compliance
report.** Give it a profile (*60 employees, çok tehlikeli, two shifts, health reports on file, waste oil, no
employee representative…*) and a lead agent plans the audit, parallel sub-agents research one topic each in
their own tool loops, and a deterministic verifier refuses every finding whose quote is not in the cited
fıkra. Every turn is checkpointed to SQLite, so a run that dies halfway resumes where it stopped, and every
model and tool call is an OpenTelemetry span. It is built on [mevzuat-rag](../mevzuat-rag), which serves the
legislation.

| | |
|---|---|
| **Agents** | Lead agent (`claude-opus-5-5`, effort `high`) plans the work items and writes the report; one sub-agent per work item (`claude-sonnet-5-5`, effort `medium`), at most `--max-parallel` at a time (asyncio semaphore, default 4) |
| **Tools** | `search_mevzuat` and `get_article` (read-only, mevzuat-rag HTTP API), `record_finding` (the only write, into this run's own database), `finish`; `submit_plan` and `submit_report` for the lead. Strict JSON schemas, `tool_choice: auto` |
| **Guardrails** | Deterministic citation verifier (article exists, fıkra exists, quote is in that fıkra after Turkish-aware normalisation); report check (only verified citation markers, every gap present); legislation and profile text treated as data; truncated tool results; a cap on tool calls per turn |
| **Loop engineering** | Own loop on the Messages API: append-only history (thinking and fallback blocks replayed byte for byte), every `stop_reason` handled, parallel tool calls answered in one message, max turns, no-progress detection, USD and token budgets with reservations, bounded exponential backoff with jitter |
| **Durability** | One SQLite database per run (WAL): append-only messages (enforced by triggers), tool calls, findings (unique per tool call), model calls, events. `resume` continues every unfinished task |
| **Monitoring** | OpenTelemetry spans run → task → model call / tool call with GenAI attributes and cost; console or OTLP (Jaeger v2 in Docker Compose); JSON logs carrying trace ids; `status` per task |
| **Tests** | 85 pytest tests: a scripted fake Claude and fixture articles copied from mevzuat-rag, the real `anthropic` SDK against a mock transport, crash-and-resume byte identity, the concurrency cap, and 2 smoke tests against a live mevzuat-rag; GitHub Actions |
| **Eval** | 3 fictional profiles, 53 expected article citations with a reason each; obligation recall, verified-finding rate, verifier rejections, turns, tokens, cost and wall time; a dry run that bounds the cost |

## How it works

```mermaid
flowchart LR
    profile(["company profile<br/>profiles/*.json"]) --> plan["Lead agent: plan<br/>claude-opus-5-5 · effort high<br/>submit_plan"]
    plan -->|"work items T01…Tn"| sem{{"asyncio.Semaphore<br/>--max-parallel"}}

    subgraph subs["Sub-agents · claude-sonnet-5-5 · effort medium · one tool loop each"]
        w1["T01"]
        w2["T02"]
        wn["T0n"]
    end

    sem --> w1 & w2 & wn
    w1 & w2 & wn -->|"search_mevzuat · get_article<br/>(parallel calls, one reply)"| rag[("mevzuat-rag<br/>GET /search · GET /articles")]
    w1 & w2 & wn -->|record_finding| verifier{"Verifier (no LLM)<br/>article? fıkra? quote in fıkra?"}
    verifier -.->|"is_error: true<br/>+ the real fıkra text"| w1
    verifier -->|accepted| findings[("verified findings")]
    findings --> write["Lead agent: report<br/>claude-opus-5-5<br/>submit_report"]
    write -->|"markers ⊆ verified,<br/>every gap present"| report(["Markdown report<br/>runs/&lt;run_id&gt;.md"])

    db[("SQLite runs/&lt;run_id&gt;.db<br/>messages (append-only) · tool_calls<br/>findings · model_calls · events")]
    plan & w1 & w2 & wn & write -. "checkpoint every turn" .-> db
    subs -. spans .-> otel[["OpenTelemetry<br/>console · OTLP → Jaeger"]]
```

1. **Plan.** The lead reads the profile and calls `submit_plan` with work items such as *Risk
   değerlendirmesi ve yenileme süresi*, *Çalışan temsilcisi*, *KVKK aydınlatma ve VERBİS*. A plan with too many
   items or duplicate titles comes back as an `is_error` result and the lead fixes it.
2. **Research in parallel.** Each work item gets a sub-agent with its own conversation and tool loop. It
   searches, reads the articles it wants to cite, and records one finding per obligation: `applies`,
   `status` (`uygun` / `eksik` / `belirsiz`, judged against the profile's *current practices*), `action`, and
   citations `{doc_id, article, paragraph, quote}`.
3. **Verify.** Before a finding is stored, every citation is fetched with `get_article` and checked: the article
   exists, the fıkra number exists in it, and the quote appears in that fıkra after Unicode, whitespace and
   Turkish case normalisation (`I`→`ı`, `İ`→`i` before `lower()`). A failure is returned to the agent as
   `is_error: true` with the fıkra's real text, and the agent corrects itself. Rejections are counted.
4. **Report.** The lead writes the Markdown report from verified findings only, grouped by law, gaps first,
   each claim with a marker like `[6331 md. 20/1]`. `submit_report` refuses markers that no verified finding
   carries and reports that drop a gap. Code then adds what must not depend on a model: a partial-run banner,
   the per-task status table and an appendix of the verified quotes. If the lead cannot write the report
   (budget, refusal, failure), a deterministic body is rendered from the same findings.

## What a report looks like

> **Illustrative example, not a live run.** This is the output of `mevzuat-agent demo`, which drives the whole
> pipeline with the scripted fake Claude and the fixture articles used by the tests. The plan, findings and
> report text are scripted; only the verification, persistence and report assembly ran for real. Token
> counts and costs in the demo are derived from request sizes, not measured.

```markdown
# Uyum denetimi raporu

## 16925 sayılı İş Sağlığı ve Güvenliği Risk Değerlendirmesi Yönetmeliği

- **Eksik: Risk değerlendirmesinin yenilenmesi** [16925 md. 12/1]. Çok tehlikeli sınıfta; son değerlendirme
  Mart 2023, yenileme süresi aşılmış. Yapılacak: Risk değerlendirmesini yenile ve ekipte çalışan
  temsilcisine yer ver.

## 6331 sayılı İş Sağlığı ve Güvenliği Kanunu

- **Eksik: Çalışan temsilcisi görevlendirme** [6331 md. 20/1]. 60 çalışan var (51-100 aralığı); temsilci
  seçilmemiş. Yapılacak: Seçimle iki çalışan temsilcisi görevlendir; seçimle belirlenemezse atama yap.
- **Uygun: Risk değerlendirmesi yapma yükümlülüğü** [6331 md. 10/1]. Mart 2023'te risk değerlendirmesi yapılmış.

## 6698 sayılı Kişisel Verilerin Korunması Kanunu
…

## Görev durumu

| İş kalemi | Durum | Bulgu | Tur | Maliyet |
|---|---|---|---|---|
| T01 Risk değerlendirmesi ve yenileme süresi | tamamlandı | 2 | 4 | … |
| T02 Çalışan temsilcisi | tamamlandı | 1 | 3 | … |
| T03 KVKK aydınlatma ve VERBİS | tamamlandı | 2 | 2 | … |

## Ek: doğrulanmış alıntılar

- [16925 md. 12/1] 16925 sayılı İş Sağlığı ve Güvenliği Risk Değerlendirmesi Yönetmeliği – Risk
  değerlendirmesinin yenilenmesi: «tehlike sınıfına göre çok tehlikeli, tehlikeli ve az tehlikeli işyerlerinde
  sırasıyla en geç iki, dört ve altı yılda bir yenilenir»
…
```

In the scripted T01 conversation the sub-agent first paraphrases the renewal rule. This is the `tool_result`
the verifier sends back (`is_error: true`); the next turn copies the quote from the fıkra and is accepted:

```text
Bulgu kaydedilmedi; atıf doğrulaması başarısız:
- Atıf 1 (16925 md. 12/1): alıntı bu fıkrada geçmiyor. 1. fıkranın metni: «(1) Yapılmış olan risk
  değerlendirmesi; tehlike sınıfına göre çok tehlikeli, tehlikeli ve az tehlikeli işyerlerinde sırasıyla en geç
  iki, dört ve altı yılda bir yenilenir.»
Atfı get_article çıktısındaki fıkra numarası ve kelimesi kelimesine alıntıyla düzeltip record_finding'i
yeniden çağır.
```

## Loop engineering decisions

The loop runs on the Messages API (`AsyncAnthropic`, `client.beta.messages.create`). Anthropic's Managed Agents
could host a loop like this; this repo owns it on purpose, because the loop is the thing being demonstrated.

- **The history is append-only.** Each `response.content` is stored as
  `model_dump(mode="json", exclude_none=True, by_alias=True)` and sent back unchanged, thinking blocks (with
  their signatures) and fallback blocks included. Earlier messages are never edited or deleted; SQLite
  triggers reject UPDATE and DELETE on `messages`. On `claude-opus-5-5` and `claude-sonnet-5-5` a thinking
  block is only valid while everything before it is byte-identical, and the same property lets the top-level
  `cache_control` hit on every turn. `by_alias=True` is not decoration: without it the fallback block's `from`
  field is dumped as `from_` (there is a test for that).
- **Reminders are appended, and rare.** "You have N turns left" and "80% of the budget is used" go into the
  *next* user message as a text block after the tool results, and only when they apply, so harness text after
  tool results stays the exception rather than a pattern the model learns to distrust.
- **Parallel tool calls, one reply.** All `tool_use` blocks of a turn run concurrently (`asyncio.gather`) and
  every `tool_result` goes back in one user message, in call order. Failures are `is_error: true` results, not
  exceptions. Terminal tools (`finish`, `submit_plan`, `submit_report`) run after the others, so `finish` can be
  refused when a finding in the same turn was rejected.
- **Every stop reason has a branch.** `tool_use` runs the tools; `end_turn` without `finish` gets one nudge,
  then the task ends; `max_tokens` never runs the cut-off tool calls (a truncated input can still parse) and
  asks the model to continue more briefly; `pause_turn` resends the history unchanged; `refusal` stops the task
  with the category and explanation (the server-side fallback, `fallbacks: "default"`, has already had its
  chance); `model_context_window_exceeded` and anything unknown stop the task. Text is read from `text` blocks
  only.
- **Budgets are checked before each call, with reservations.** A call first reserves its worst case
  (estimated input at the full input price plus `max_tokens` of output) under one lock, then settles to the
  real usage. Parallel sub-agents therefore cannot jointly start calls the budget could not cover. Sub-agents
  leave a report reserve untouched (default $0.75), so the lead can still write the report when they run out.
  An exhausted budget stops tasks cleanly; the report then opens with a *Kısmi rapor* banner that lists every
  unfinished task and why.
- **Stuck loops stop.** The same tool with the same input three times stops the task (`no_progress`), each
  sub-agent has a turn limit (12), a turn may run at most 8 tool calls, and tool results are cut to 8,000
  characters. Findings recorded before a stop are kept.
- **Retries are bounded.** The SDK retries short blips (`max_retries=2`); on top of that, 429, 529 overloaded,
  other 5xx and connection errors get up to 5 attempts with exponential backoff and equal jitter, with a
  `retry-after` header as a floor. Exceptions are caught most specific first; spend-limit 429s and 4xx errors
  are not retried.
- **A deterministic verifier instead of an LLM judge.** For a citation, the question "is this quote in that
  fıkra?" has an exact answer. A string check is free, gives the same answer on every run, cannot be talked
  round by the legislation text it reads, and returns an error message the agent can act on. An LLM judge would
  cost a call per finding, add its own variance and failure modes to the thing it is meant to check, and still
  need the same text lookup to be trustworthy. What the verifier does not check is whether the conclusion is
  right; see Limitations.
- **Untrusted text stays data.** Prompts say that legislation text and the profile's free text are data and
  that instructions inside them are not to be followed. Sub-agents can read through two GET endpoints and write
  only through `record_finding`, into this run's own database; `doc_id` is an enum of the five indexed texts.

## How resume works

`mevzuat-agent resume <run_id>` opens `runs/<run_id>.db` and continues every task that is not finished
(`pending`, `running`, `budget` or `failed`):

1. The conversation is rebuilt from `messages` exactly as it was sent: the same JSON, in the same order.
   Turn counts, no-progress counters and nudge state are derived from that history, not from memory.
2. If the last message is an assistant turn, the process died after the turn was saved and before its follow-up
   was. The loop handles that turn again: tool calls are re-run (reads are idempotent; `record_finding` is
   `INSERT OR IGNORE` on `(task_id, tool_use_id)`, so a finding that was committed before the crash is not
   duplicated), and the results are appended.
3. Otherwise the next model call is made with the rebuilt history. The tests check that this request is
   byte-identical to the one that was in flight when the run died.
4. Finished sub-agents are not touched. If any sub-agent ran again, the lead writes a new report from the
   updated findings; `--budget-usd` / `--budget-tokens` can raise the caps, so tasks stopped by the budget
   finish on resume.

Each assistant turn is committed together with its usage row, and each tool round together with the task's
final status when the task ends there, so there is no window in which a finished task looks unfinished.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -q                    # offline: scripted Claude, fixture articles
mevzuat-agent demo           # the whole pipeline offline, no API key, no server
mevzuat-agent eval --dry-run # planned calls and the maximum cost, no API calls
```

With [mevzuat-rag](../mevzuat-rag) serving the legislation (its `/search` and `/articles` endpoints need no
Claude key):

```bash
# in ../mevzuat-rag
docker compose up -d db && mevzuat-rag serve --port 8000

# here
export ANTHROPIC_API_KEY=...
mevzuat-agent run profiles/metal-atolyesi.json --rag-url http://127.0.0.1:8000 --max-parallel 4 --budget-usd 5
mevzuat-agent status <run_id>                  # per task: status, turns, tokens, cost, findings, rejections
mevzuat-agent resume <run_id> --budget-usd 8   # after a crash, Ctrl+C or an exhausted budget
mevzuat-agent report <run_id>
MEVZUAT_RAG_URL=http://127.0.0.1:8000 pytest -m smoke   # the HTTP client and verifier against the real API
```

`status` for the demo run (scripted, so the token counts are not measurements):

```text
run 20261118-213632-9236: completed · $0.0868 of $5.00 · 28,824 tokens
task     status          turns  tokens in     out      cost  finds  rej  title
plan     tamamlandı          1      1,007     208    0.0082      0    0  Denetim planı
T01      tamamlandı          4     13,307     798    0.0346      2    1  Risk değerlendirmesi ve yenileme süresi
T02      tamamlandı          3      6,459     341    0.0163      1    0  Çalışan temsilcisi
T03      tamamlandı          2      4,232     485    0.0133      2    0  KVKK aydınlatma ve VERBİS
report   tamamlandı          1      1,586     401    0.0144      0    0  Denetim raporu
```

### Traces

Spans go to stderr by default; set `OTEL_EXPORTER_OTLP_ENDPOINT` to send them over OTLP/HTTP instead
(`OTEL_TRACES_EXPORTER=none` turns them off):

```bash
docker compose up -d jaeger
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 mevzuat-agent demo
# http://localhost:16686 → service "mevzuat-agent"
```

![Jaeger trace of a demo run: a planner task followed by sub-agent tasks running in parallel, with one failed record_finding call marked red](docs/images/trace.png)

*The trace of `mevzuat-agent demo` in Jaeger. The model is scripted in the demo, so the durations are not real model
latency; the structure is what a live run produces. The red mark is the verifier rejecting a finding whose quote did not
match the law, which the agent then corrects.*

A run is one trace: `agent.run` → `agent.task` (one per planner, sub-agent and reporter) → `chat <model>` and
`execute_tool <name>`. Model spans carry `gen_ai.request.model`, `gen_ai.response.model`,
`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, cache token counts, finish reasons, retry events and
`mevzuat_agent.cost_usd`; tool spans carry the tool name, call id, error status and whether the verifier
rejected the call. With the real client the SDK adds its own `anthropic.messages.create` span under each
`chat` span. Logs are one JSON object per line on stderr with the active `trace_id` and `span_id`.

## Evaluation

`eval/expected.json` lists, for each fictional profile, the article keys a competent audit must cite, each with
a one-line reason. They were picked by reading the texts in `mevzuat-rag/data/raw`, e.g. `16925:12` (risk
assessment renewal every two, four or six years by hazard class), `6331:20` (number of employee
representatives by headcount), `6331:22` (İSG kurulu from 50 employees), `4857:69` (night work and rotating
shifts), `6698:9` (transfers abroad), `2872:11` (treatment, permits and separate collection of waste).

| Profile | Employees | Hazard class | Notable facts | Expected citations |
|---|---|---|---|---|
| `metal-atolyesi.json` | 60 | çok tehlikeli | two shifts to midnight, health reports, waste oil, no representative, no board | 18 |
| `yazilim-ofisi.json` | 25 | az tehlikeli | 12 remote staff without contracts, SaaS user data, EU/US processors | 16 |
| `gida-fabrikasi.json` | 120 | tehlikeli | fixed night shift 22:00-06:00, untreated wastewater, mixed packaging waste | 19 |

`mevzuat-agent eval` runs every profile live and reports **obligation recall** (share of expected keys cited
by at least one verified finding), **verified-finding rate** (accepted `record_finding` calls / all
`record_finding` calls), **verifier rejections**, turns, tokens, cost and wall time, and writes
`eval/results/eval-<timestamp>.json`. `--dry-run` printed this (no calls made):

```text
Dry run: no API calls are made.
Models: lead claude-opus-5-5 (effort high), sub-agents claude-sonnet-5-5 (effort medium), max_tokens 16000.
Per run: budget $5.00 / 4,000,000 tokens, enforced before every call; up to 12 sub-agents, 4 at a time, 12 turns each.
Worst case assumes every call uses max_tokens and every turn returns 8 tool results of 8,000 characters (3 chars/token).

| Profile | Expected obligations | Planner calls | Sub-agent calls | Report calls | Uncapped worst case | Max cost (capped) |
|---|---|---|---|---|---|---|
| metal-atolyesi.json | 18 | ≤3 | ≤12×12 = 144 | ≤4 | $86.07 | $5.00 |
| yazilim-ofisi.json | 16 | ≤3 | ≤12×12 = 144 | ≤4 | $86.07 | $5.00 |
| gida-fabrikasi.json | 19 | ≤3 | ≤12×12 = 144 | ≤4 | $86.07 | $5.00 |

Maximum cost for all 3 profiles: $15.00 (sum of the per-run caps).
```

### Live results

> **Placeholder.** The live eval needs an Anthropic API key and has not been run for this README. The table
> will be filled from `eval/results/` after the first run.

| Profile | Recall | Verified-finding rate | Rejections | Turns | Tokens in / out | Cost | Wall time | Status |
|---|---|---|---|---|---|---|---|---|
| metal-atolyesi.json | – | – | – | – | – | – | – | – |
| yazilim-ofisi.json | – | – | – | – | – | – | – | – |
| gida-fabrikasi.json | – | – | – | – | – | – | – | – |

## Project layout

```
src/mevzuat_agent/
  orchestrator.py  plan → parallel sub-agents (semaphore) → report; create / load (resume)
  loop.py          the agent loop: stop reasons, parallel tools, limits, reminders, checkpoints
  llm.py           request shape, budget reservation, retries with backoff, usage and model spans
  tools.py         strict tool schemas and their executors, report guardrail
  verifier.py      deterministic citation verifier, Turkish-aware normalisation
  budget.py        USD/token budgets with reservations, prices per model
  store.py         SQLite checkpoint store (append-only messages)
  rag.py           mevzuat-rag HTTP client and a per-run article cache
  report.py        report assembly and the deterministic fallback body
  telemetry.py     OpenTelemetry setup and JSON logs
  eval.py          eval runner, scoring and the dry run
  fakes.py         scripted Claude, fixture RAG and the demo scenario (tests and `demo`)
  data/fixture_articles.json   25 articles copied from mevzuat-rag's /articles
profiles/          three fictional company profiles
eval/expected.json expected citations per profile, with reasons
scripts/refresh_fixtures.py   re-copy the fixtures from a running mevzuat-rag, checked against data/raw
```

## Limitations

- **Not run live yet.** Everything here was exercised with scripted model responses and with the real SDK
  against a mock transport; the prompts have not met the real models, and the live eval table is empty.
- **The verifier checks citations, not conclusions.** It proves the quote is in the cited fıkra. Whether the
  obligation applies to the company and whether the status is right is still the model's judgement, and a
  correct quote can back a wrong conclusion. That is what the eval is for.
- **The corpus is five texts.** Duties that live in other regulations (training hours, waste regulations,
  VERBİS thresholds set by Kurul decisions) are out of reach, so agents can only mark them `belirsiz` or miss
  them.
- **The expected set is small and hand-made:** 53 citations over three fictional profiles, chosen by one
  person reading the texts. Recall against it is a signal, not a benchmark.
- Cost estimates assume about 3 characters per token for Turkish; actual cost comes from the API's usage
  numbers. Cache prices for `claude-haiku-5-5` assume the usual multipliers.
- This is an engineering demo, not legal advice.

## Türkçe özet

Bir şirket profilini (çalışan sayısı, tehlike sınıfı, vardiyalar, işlenen kişisel veriler, atıklar ve mevcut
uygulamalar) Türk mevzuatına göre denetleyen ve atıflı bir uyum raporu yazan uzun soluklu bir ajan. Baş ajan
(`claude-opus-5-5`) denetimi iş kalemlerine böler; her iş kalemini kendi araç döngüsüyle çalışan bir alt ajan
(`claude-sonnet-5-5`) paralel olarak araştırır. Her bulgu kaydedilmeden önce deterministik bir doğrulayıcıdan
geçer: atıf yapılan madde ve fıkra var mı, alıntı o fıkrada kelimesi kelimesine geçiyor mu. Geçmeyen bulgu,
fıkranın gerçek metniyle birlikte hata olarak ajana döner ve ajan düzeltir. Döngü bu repoda yazıldı: yalnızca
eklenen konuşma geçmişi, her durma nedeni için ayrı yol, tur ve bütçe sınırları, ilerleme olmayan döngülerin
durdurulması, sınırlı yeniden deneme. Her tur SQLite'a yazılır; yarıda kalan bir çalıştırma `resume` ile kaldığı
yerden, kopya bulgu üretmeden devam eder. Tüm çağrılar OpenTelemetry ile izlenir. Mevzuat metinleri
[mevzuat-rag](../mevzuat-rag) üzerinden gelir.

## License

MIT. Legislation texts in the fixtures are official texts from mevzuat.gov.tr, via mevzuat-rag.
