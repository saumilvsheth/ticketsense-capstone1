# TicketSense: project plan

- I wrote this plan on **20 December 2026**, before building the app; the due date was **23 December 2026**.
- **Status, 27 December:** the notebook meets every target, and the production app is built, tested and deployed
  (simulation run 22 December). Langfuse tracing is optional and off unless keys are set. README.md has the results.
- I've marked the items that were later settled as **decided** or **done**. The rest is the plan as I wrote it.

## 1. Deliverables

1. **Graded notebook:** `TicketSense_Assignment.ipynb`, all **12 tasks** with live outputs.
   - Results: intent accuracy **0.900**, agent action accuracy **0.906**, zero unverified facts, zero policy
     violations, **5 of 5** API tests.
   - (The first draft of this plan said 0.938. The agent was re-run after I tightened its prompt, and 0.906 is the
     final number.)
2. **Production app:** FastAPI backend, Streamlit interface, Postgres, Langfuse tracing, on a public link.

<ins>The notebook comes first. If time runs short, the production app loses features; the notebook does not.</ins>

## 2. Decisions so far

| Topic | Decision |
|---|---|
| Code | I write it with the help of AI; two graded written answers and the short note |
| Interface | Streamlit: chat, review queue, dashboards |
| Human review | Failed or uncertain tickets, plus money-related ones; two roles, analyst and manager |
| LLM judge | Every agent reply during evaluation; only risky replies live |
| Tracing | Langfuse Cloud |
| Models | Notebook: the two Groq models the brief requires. Production: same two, set in configuration |
| Running mode | Simulation on Groq's free plan. The app replays saved real model answers; live calls are off by default |

## 3. How a production ticket flows

1. **Input guardrails:** length and format limits, rate limit, prompt-injection check, personal-data masking.
2. **Classify:** one of 12 intents or OTHER, validated against a strict contract.
3. **Agent:** looks up the order with tools, then *proposes* a reply and an action. Lookups run immediately; changes do not.
4. **Verify:** the four layers in section 4.
5. **Route:** send, or hold for a reviewer.
6. **Execute:** a cancellation or refund runs only after verification and any approval, and only once even if the request is repeated.
7. **Record:** decision record, trace, tokens, cost.

**Where the notebook differs (step 3):**
- In the brief, the agent's tools act directly, and the result is verified afterwards.
- <ins>In production I hold the change back, because checking after a wrong cancellation is too late.</ins>

## 4. Verification

| Layer | Checks | If it fails |
|---|---|---|
| 1. Grounding | Every order ID, tracking ID, amount and date matches the tool result for *this* order and the right field | Human |
| 2. Action | The reply claims only what was proposed or actually succeeded | Human |
| 3. Policy | Rules in code: refund limit, return window, order status, existing refund | Human |
| 4. LLM judge | Misleading wording, missed question, unsupported claims with no number in them | Human |

- The judge can escalate a ticket. It can never overrule layers 1 to 3.
- **Risky live replies** that get the judge: money, cancellations, low classifier confidence, or an injection warning.
- **Testing the judge (plan):** I label about **30** replies, including deliberately wrong ones, and report how often
  it misses a bad reply and how often it flags a good one.
  - **Done differently:** I tested it on **10** replies damaged on purpose by code plus **22** verified originals
    (see README, Results).

## 5. Human review (decided)

| Case | Analyst | Manager |
|---|---|---|
| Failed or uncertain, no money involved | Approves, edits or rejects | Can also act |
| Refund, or cancellation that triggers a refund | Reviews and recommends | Final approval |

- Reading out an existing refund's status moves no money, so it goes out automatically if verified.
- **Sample check:** the analyst also reviews a random **5%** of replies that were sent automatically, marking each
  correct or incorrect. This catches mistakes that passed every check.
- An edited reply is verified again before sending.
- Every decision is logged with who, when and why.

## 6. Explaining a recommendation

Each ticket has a decision record showing:
- intent and confidence;
- each tool call and result, and a citation for every fact;
- the policy clause applied and the result of each check;
- the judge's verdict and the reviewer's decision;
- tokens and cost.

<ins>It is built from what the system did, not from the model's account of its reasoning.</ins>

## 7. Data pipeline

Two sources: the Bitext customer messages (**26,872** rows, **27** intents) and Kartly's **148** mock orders from
the starter notebook.

### What the data looks like (profiled 20 December)

| Check | Result |
|---|---|
| Missing or blank values in the messages | None, in any column |
| Duplicate messages after normalising | 2,598, leaving 24,274 unique |
| Same message with two different intents | None |
| Messages containing placeholders | 6,670 |
| Rows the dataset tags as containing typos | 5,286 |
| Rows per intent | 950 to 1,000 before removing duplicates; 436 to 997 after |
| Orders with no tracking ID, courier or ship date | 60, all placed, packed or cancelled, so expected |
| Shipped or delivered orders missing a tracking ID | None |

The data is already clean, so my missing-data rules below mainly protect the live app against bad future input.

### Steps

The notebook already covers loading, duplicates, intent mapping, splitting and overlap checks. Profiling, row
validation, logging and charts are new.

| Step | What happens | Output |
|---|---|---|
| 1. Load | Download the dataset once and save an untouched raw copy | Raw data |
| 2. Profile | Count rows, types, missing values, duplicates, message lengths and intents | Data quality report |
| 3. Validate | Check every row against a strict contract; set failures aside with a reason | Valid rows, rejected rows |
| 4. Clean | Apply the rules below | Clean data |
| 5. Map | Convert the 27 intents to Kartly's 12 or OTHER; stop if any intent is unmapped | Labelled data |
| 6. Split | DEV 30, TEST 60, POOL 30; stratified, seed 42, reserved tickets excluded | Three fixed sets |
| 7. Check | Confirm sizes, label counts and no overlap; stop the run if any check fails | Pass or fail log |

- One command runs every step, and the same input always gives the same output.
- Each run logs row counts in and out of every step, so no rows disappear unnoticed.

### Cleaning

- **Duplicates:** compare on normalised text (case and spacing) and keep the first row, as the brief requires.
- **Placeholders:** replace `{{Order Number}}` and similar with Kartly-style values. None may remain.
- **Text:** left as written. Case and spacing are normalised only for finding duplicates.
- **Kept on purpose:** spelling mistakes, slang and missing punctuation. Real customers write this way, and the old
  system failed on it, so correcting them would make accuracy look better than it is.

### Missing data

| Case | Treatment |
|---|---|
| Message text missing or blank | Reject the row; never invent text |
| Intent missing | Reject the row; never guess a label |
| Order field empty for a valid reason, such as no tracking ID before shipping | Keep it empty; the agent says it is not available yet |
| Order field missing when it should exist, such as a shipped order with no tracking ID | Flag it, and send the ticket to a human |
| Customer gives no order ID | Ask for it |

<ins>I never fill missing values with averages or estimates.</ins> An invented amount or date is exactly the error
this system must prevent.

### Visualization

- **Data:** rows per intent before and after mapping, message length, missing values by column, rows kept at each
  step, label balance across the three sets.
- **Orders:** orders by status, amounts against the ₹5,000 limit, days since delivery against the 7-day window.
- **Results:** confusion matrix, accuracy per intent, accuracy against cost.

These charts live on the Streamlit app's Data and Dashboards pages. The graded notebook keeps to the brief's
libraries and printed tables. I don't read TEST messages while writing prompts.

## 8. Evaluation and dashboards

- **Notebook targets:** intent accuracy at least **0.85**, agent action accuracy at least **0.80**, zero unverified
  facts sent, zero policy violations, **5 of 5** API tests.
- **Production tests:** the same sets as a regression suite, plus prompt injection, spelling mistakes, negation
  ("I do NOT want a refund") and someone else's order ID.
- **Accuracy against tokens:** each prompt, model and judge setting plotted by accuracy and cost per 1,000 tickets.
- **Dashboards:** quality, cost and tokens, latency, escalation reasons, reviewer agreement.

With 60 TEST tickets, one ticket moves accuracy by **1.7 points**, so small differences are not meaningful.

### Recording accuracy

Accuracy is correct answers divided by total tickets, reported overall and per intent.

| Measure | Compared against |
|---|---|
| Intent accuracy | Dataset labels mapped to Kartly's 12 intents or OTHER (60 TEST tickets) |
| Agent action accuracy | Expected action for each of the 32 agent tickets |
| Unverified facts, policy violations | Order records, using the brief's audit, and the written policy |
| Judge accuracy | About 30 replies labelled by hand |

Where it is recorded:

1. **Notebook:** printed tables and the final pass/fail summary, which are graded.
2. **Results files in the project:** one row per ticket (expected, actual, correct or not, prompt version, model,
   tokens, cost, latency) and one summary row per run.
3. **Production app:** the same results in Postgres for the quality dashboard, with scores attached to Langfuse traces.

**New messages have no known right answer,** so their accuracy can't be calculated directly. Instead:
- I track verification failures, escalations, reviewer approvals, edits and rejections, and the error rate found in
  the 5% sample check.
- Small samples give only a rough error rate, so the dashboard shows the number checked beside it.
- Reviewer corrections become new regression tests, never additions to TEST.

## 9. Hosting (done)

| Part | Service | Free-plan limit |
|---|---|---|
| API and Streamlit | Render, two services | Sleep after 15 idle minutes; about a minute to wake |
| Database | Neon Postgres | 1 GB per project. Chosen because Render's free database expires after 30 days and its local files are lost on restart |
| Traces | Langfuse Hobby | 50,000 units a month, 30 days of history |

- The public link uses mock data only. Visitors can use chat; reviewer pages need a login.
- A daily usage cap protects the model budget.
- Ticket text is masked before tracing and never written to application logs.

## 10. Main risk: Groq's free limit

The brief assumes **1,000** requests a day per model. Groq's documentation, which I checked on 15 December, now
lists **100 a day and 10 a minute**. My account's limits page is the final word.

| Model | Minimum requests for one full notebook run | Days on the free plan |
|---|---|---|
| Small | 170 (20 baseline + 90 prompt comparison + 60 TEST) | 2 |
| Large | About 120 (60 TEST + roughly 2 for each of 32 agent tickets) | 2 |

That is before any prompt changes, retries, the judge or a public demo. Saved answers don't count again, but
changing a prompt does.

<ins>The static dataset helps, but does not remove the limit.</ins> The 26,872 messages are inputs; each one still
needs a model call the first time it is processed. Two things keep calls down:

- I use only the samples the brief asks for (20 SAMPLE, 30 DEV, 60 TEST, 30 POOL, 32 agent tickets), not the full
  dataset.
- Every answer is saved, so repeat runs make no new calls. The public app offers preset tickets replayed from saved
  answers, clearly labelled as replays. Typing a new message needs live mode, which is off by default and capped per
  day when on.

**Decision:** stay on the free plan and spread the first-time calls over several days. Building and testing the app
uses stand-in models, so it doesn't wait for quota.

**Update, 20 December:** the notebook's calls are done (**120** small, **129** large) and its answers are saved.
Remaining quota goes to the production agent and the judge.

## 11. Submission rules

- No API key in any file, output or screenshot.
- No TEST ticket in any prompt; few-shot examples come only from POOL.
- TEST is run once, at the end.
- The GitHub repository stays private until submission, then goes public, so the solution is not shared with
  classmates early.
- Check that the course allows AI-written code. The playbook says "submit your own work".

## 12. Open items (both decided)

1. **Section 5 approval split:** decided as in section 5.
2. **Judge model:** decided, `qwen/qwen3.8-27b` on Groq, used only in the production app. It has its own free 100
   requests a day and is a different model family from the agent, so they are less likely to share mistakes.
