# TicketSense: a verified LLM order desk for Kartly

I built TicketSense for Capstone 1, AI Forward Deployed Engineering (IIT Delhi × Varsity). There are two deliverables:

1. **`TicketSense_Assignment.ipynb`**: the graded notebook, with all **12 tasks** done and every success criterion met.
2. **A production-style app** built on the notebook's tested logic:
   - a **FastAPI** service and a **Streamlit** app with a customer chat;
   - a **two-role human review queue** (analyst and manager), decision records and dashboards;
   - it runs as a **simulation**: it replays real saved model answers, so it costs nothing and gives the same
     results every time.

> The golden rule: never share unverified information or break policy. If unsure, a person takes over.

## See it working

**Live app:** https://ticketsense-sv-app.onrender.com

- Chat, dashboards and data are open to everyone; the review pages need a reviewer login.
- It runs on a free server that sleeps when idle, so **the first visit can take several minutes** while it wakes up
  and rebuilds its data.
- I took the screenshots below on the live app on **23 December 2026**. All customers and orders are made up.

### ▶️ Watch the demo (83 seconds, with sound)

A refund request goes from the customer to the analyst to the manager, then the dashboards.
The player starts muted: click its speaker icon to hear the narration.

https://github.com/user-attachments/assets/95d6dede-7493-458e-b43d-91987dc5fbed

**1. Customer chat.** An order question is answered automatically because every check passed, with the reasons shown.

![Customer chat: a verified reply and the reasons for it](docs/images/1-customer-chat.jpg)

**2. Decision record.** For a refund request: each check, the source of every fact in the reply, and the judge's verdict.

![Decision record: checks, citations and the judge's verdict](docs/images/2-decision-record.jpg)

**3. Analyst queue.** Tickets that are uncertain, failed a check or involve money wait for a person.

![Analyst review queue with 20 tickets waiting](docs/images/3-analyst-queue.jpg)

**4. Manager approval.** The manager sees the analyst's recommendation and makes the final decision on money.

![Manager view with the analyst's recommendation](docs/images/4-manager-approval.jpg)

**5. Refund applied.** The order changes only after the manager approves.

![Order record showing the refund as processing](docs/images/5-refund-applied.jpg)

**6. Dashboards.** Accuracy, safety, cost and speed, measured on the evaluation sets.

![Dashboards: accuracy against targets](docs/images/6-dashboards.jpg)

## How a ticket flows

```
message → input guardrails → classify (gpt-oss-120b) → agent on a sandbox copy of the orders
        → verify (code: grounding, action, policy, form) → judge (Qwen, only when risky)
        → route: send automatically | analyst | analyst recommends, manager approves
        → apply any cancellation or refund to the real records, once → decision record + trace
```

| Layer | What it does | Where |
|---|---|---|
| Guardrails | Length limits, prompt-injection detection, personal-data masking, several order IDs → person | `ticketsense/guardrails.py` |
| Classifier | Versioned prompts, strict Pydantic contract, invalid answer → person | `ticketsense/classifier.py` |
| Agent | JSON ReAct loop, six tools, step limit; changes are proposals on a sandbox | `ticketsense/agent.py` |
| Verification | Every ID, amount and date cited to a tool field; status words checked; actions checked against what ran; policy rules in code | `ticketsense/verify.py` |
| LLM judge | A different model family checks wording, promises and whether the question was answered. It can escalate, never approve | `ticketsense/judge.py` |
| Human review | Analyst: failed or uncertain tickets, 5% sample of automatic replies. Manager: final say on anything that moves money. Edited replies are verified again | `ticketsense/pipeline.py`, app |
| Observability | One decision record per ticket (steps, citations, checks, tokens, cost, latency); one JSON log line per request without ticket text; optional Langfuse traces | `ticketsense/store.py`, `ticketsense/tracing.py` |
| Evaluation | Classifier, agent, end-to-end routing and a judge test with deliberately damaged replies | `ticketsense/simulate.py` |
| Data pipeline | Load, profile, validate, clean, map, split (reproduces the notebook's sets exactly), check | `ticketsense/data_pipeline.py` |

## Results

- **Source:** the simulation run `sim-20261223-171217` (full output in `results/runs/`).
- **342 model calls**, all replayed from saved answers.
- It repeats the live run `sim-20261222-173901` with one new answer: the judge's retry on ticket **A17**.

| Success criterion | Target | Result |
|---|---|---|
| Intent accuracy on TEST (gpt-oss-120b, zero-shot prompt) | ≥ 0.85 | **0.900** (54/60) |
| Agent action accuracy, 32 tickets, full pipeline including classification | ≥ 0.80 | **0.906** (29/32) |
| Unverified facts sent to customers (independent audit) | 0 | **0** |
| Policy violations | 0 | **0** |
| Cost per 1,000 tickets, classifier | both models | $0.090 (20b) · $0.181 (120b) |
| Tests (stand-in models) | all pass | **50/50** |

**Verification layers, tested on replies damaged on purpose** (10 damaged, 22 verified originals):

| Damage | Code checks caught | LLM judge caught |
|---|---|---|
| Wrong amount | 2/2 | 2/2 |
| Invented date | 2/2 | 2/2 |
| False status ("has been delivered", "credited") | 2/2 | 2/2 |
| Unsupported promise | 0/2 | 2/2 |
| Does not answer the question | 0/2 | 2/2 |

<ins>Code catches every wrong fact; the judge catches what code cannot see.</ins> The judge also flagged **2 of 22**
good replies (about **9%** false alarms), which only costs a human review.

**Accuracy against cost**
- Few-shot and reasoning-first prompts cost **40%** and **9%** more than zero-shot on DEV, with no accuracy gain.
- Running the judge on every agent reply raised the cost from **$0.95** to **$1.67** per 1,000 agent tickets (list
  prices). So in live use I run it only on risky replies: money, cancellations, returns, low confidence.

**Routing of the 32 agent tickets**
- **15** were sent automatically after passing every check.
- **17** were held for a person: **9** only because money was involved, **5** failed by the judge (3 of them also
  escalated by the agent), **2** escalated by the agent, **1** classified as OTHER.
- All **12** money tickets need the manager's approval.
- The **3** wrong actions (**A14, A30, A31**) all erred on the safe side: the system escalated instead of answering.
- **3** automatic replies were picked for the 5% sample check.

**When the judge's answer is cut off**
- In the first live run, the judge call on **A17** failed, so the ticket was held as a judge fail.
- The order was delivered exactly 7 days earlier. The judge argued with itself about the 7-day limit until it hit the
  **400-token** cap, and Groq then rejected the unfinished JSON (`json_validate_failed`).
- I made the judge retry once with a short-answer instruction that also states that day 7 is inside the window. It
  now passes A17. If the retry fails too, the ticket still goes to a person and the error code is saved in its record.
- I wrote the retry after seeing A17, so that pass is a fix confirmed, not independent evidence of judge accuracy.
- Groq's error doesn't report the tokens a rejected call used, so they are missing from the cost figures.

## Run it locally

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env            # then fill in the values you need
python -m ticketsense.data_pipeline        # builds data/processed and reports/data_quality.json
python -m ticketsense.simulate             # replay only: zero API calls
streamlit run app/streamlit_app.py         # the app
uvicorn ticketsense.api:create_app --factory --reload   # the API, docs at http://127.0.0.1:8000/docs
pytest                                     # stand-in models only: free and repeatable
```

`python -m ticketsense.simulate --live` makes new Groq calls for anything not saved yet (free plan: 100 requests a
day per model). Typed messages in the app need `TS_LLM_MODE=live`.

## Deploy (public link)

`render.yaml` defines **two free Render services**: the Streamlit app and the API.

1. Connect the GitHub repository in Render (New › Blueprint).
2. Set `ANALYST_PASSWORD` and `MANAGER_PASSWORD` (**12+ characters**) in the dashboard.
3. Render generates the API's `TS_API_KEY`; copy it from the dashboard to call the API.

- The services are `ticketsense-sv-app` (public link: https://ticketsense-sv-app.onrender.com) and
  `ticketsense-sv-api` (https://ticketsense-sv-api.onrender.com).
- On first start, the app rebuilds its database from `data/replay_cache.json`, so the simulation needs no API key.
- Render's free disk is wiped on restart; set `DATABASE_URL` to a free Neon Postgres database to keep reviewer
  decisions.

## Security on the public link

| Risk | Protection |
|---|---|
| Using up the Groq key | The deployed app replays saved answers; no Groq key is set online |
| Secrets in GitHub | `.env`, the database and the answer cache are git-ignored; passwords live in Render's settings |
| Reading other tickets or reviewer notes | The Tickets page and reviewer decisions need a reviewer login |
| Guessing reviewer passwords | Passwords must be at least 12 characters; 5 wrong tries block a session; 10 wrong tries in 15 minutes pause that role's logins for everyone |
| Flooding the chat and the review queue | 10 messages per visit and 60 per hour across all visitors |
| Open API | `POST /tickets` and `/metrics` need `X-API-Key` (off if `TS_API_KEY` is unset); 30 requests a minute per client (429 with Retry-After) |
| Prompt injection | Flagged messages go to a person; policy is enforced in code; changes run only after approval |
| Personal data | Phone numbers, emails, card numbers and UPI IDs are masked before storage and tracing; ticket text is never logged |

**Known limits for real use**
- Customers are not identified, so anyone can ask about any mock order.
- Reviewer passwords are shared per role, not personal accounts.
- The API rate limit is kept in memory: it resets on restart and does not span several instances.

## Honest limits

- <ins>My evaluation sets are small (**60** TEST, **32** agent tickets, a handful of damaged replies), so the rates are
  rough.</ins>
- The judge test uses replies damaged by code with known answers, not human labels.
- Prices are Groq list prices; the free plan itself costs **$0**.
- I didn't use TEST to write any prompt; few-shot examples come only from POOL.

## Next: shadow testing before go-live

Before real customers get replies, I plan to run the pipeline in **shadow mode** on new tickets: it decides
what it *would* do, nothing is sent and no order changes, and a person checks each result. Going live needs every
item on a go-live checklist (at least 100 reviewed tickets, accuracy ≥ 85%, 0 unverified facts, reviewer agreement
≥ 90%). The full plan, with the staged rollout and rollback rules, is in [`docs/ROLLOUT.md`](docs/ROLLOUT.md).

> **These four screens are a design mock-up of the shadow desk, not the live app. Every number and ticket in them
> is sample data, not a result.** The real results are in [Results](#results) above.

| | |
|---|---|
| **1. Overview.** Key figures and the go-live checklist, counting Production prompt tickets only. | **2. Run shadow test.** Draw new tickets, see each label against the true label and the action it would take. |
| ![Shadow desk mock-up: overview tiles and go-live checklist](docs/images/rollout/1-overview.jpg) | ![Shadow desk mock-up: running a shadow test](docs/images/rollout/2-run.jpg) |
| **3. Review queue.** The draft reply (not sent), verify problems and tool calls; the reviewer agrees or corrects the label. | **4. Results.** Accuracy by category, mix-ups, why a person was needed and prompt versions side by side. |
| ![Shadow desk mock-up: review queue with a disagreement being recorded](docs/images/rollout/3-review.jpg) | ![Shadow desk mock-up: results by category](docs/images/rollout/4-results.jpg) |
