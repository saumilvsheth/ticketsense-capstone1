# Pre-production rollout plan: shadow testing, then a staged go-live

- My deployed app replays saved model answers, so it shows how the system behaves on the evaluation sets.
- <ins>Before any real customer gets a reply, I want the system to prove itself on tickets it has never seen.</ins>
  This plan describes how I'd do that.
- The screens in the README are a **design mock-up** of the shadow desk described here, with sample data. It is
  planned work, not built yet.

## 1. Shadow mode: decide, but never send

| Step | What happens |
|---|---|
| Draw tickets | New Bitext tickets, balanced across the 13 labels. Any ticket whose normalised text appears in SAMPLE, DEV, TEST, POOL, RESERVED or the agent set is excluded, so nothing tuned on is reused. Order-number placeholders are filled with mock Kartly order IDs. |
| Run the pipeline | The same code as production: guardrails, classifier (`v1-zero`, `gpt-oss-120b`), agent on a sandbox copy of the orders, verification, judge when risky. |
| Hold everything | The draft reply is stored, never sent. The sandbox is thrown away after each ticket, so no order changes. |
| Record | One row per ticket: text, true label, predicted label, confidence, action, draft reply, verify problems, tool steps, tokens, latency, cost, prompt version, model. |
| Review | A person agrees, or marks the right label and adds a note. |

**Prompt experiments.** `v1-zero` is the Production prompt. `v2-fewshot` and `v3-cot` can be run in the same desk as
**Experiments**. Their rows are tagged and compared side by side, but they never count towards go-live.

## 2. Go-live checklist

All four must hold on Production prompt tickets:

| Criterion | Target | Why |
|---|---|---|
| Tickets reviewed by a person | ≥ 100 | Small sets give rough rates (see Honest limits) |
| Accuracy on true labels | ≥ 85% | Same bar as the notebook's TEST target |
| Unverified facts in a final reply | 0 | The golden rule |
| Reviewer agreement with the system | ≥ 90% | People trust what it would have done |

## 3. Staged rollout after the checklist passes

| Stage | Real tickets | Who sends the reply | Move on when |
|---|---|---|---|
| A. Shadow | 0% | Nobody: draft only | Checklist met |
| B. Assisted | 5% | A person approves every reply before it is sent | 1 week with no unverified fact and agreement ≥ 90% |
| C. Partial | 25% | Automatic for checks-passed replies; money still needs the manager | 2 weeks within targets |
| D. Full | 100% | As in production, with the 5% sample check | – |

**Roll back one stage at once** if any of these happens: one unverified fact or policy violation reaches a
customer; accuracy on reviewed tickets drops below 85% over the last 50; the share sent to a person jumps by more
than half; the model provider fails for more than 15 minutes (everything then goes to a person anyway).

## 4. Cost and quota

- Each shadow ticket uses about 3–4 Groq requests (classify, agent steps, judge when risky).
- The free plan allows 100 requests a day per model, so the desk caps itself at 25 tickets a day and shows the requests left.
- At that rate, the 100 reviewed tickets take about 4 days.
- Answers are cached, so a repeated ticket is free. A **Replay** mode uses saved answers only, for demos with no quota.

## 5. Where it runs

The desk runs as one more page set on the existing Render services, protected by the reviewer login. Results are
kept in Neon Postgres, so they survive Render's free-plan restarts. Health checks (`/healthz`, `/_stcore/health`)
stay as they are.

## 6. How we will know it works

- **Unseen check:** a test asserts that no drawn ticket's normalised text is in any notebook set.
- **No side effects:** a test runs a cancellation in shadow mode and asserts the orders are unchanged.
- **Parity:** with live calls blocked, the shared code still reproduces TEST accuracy 0.900 and agent accuracy 0.906.
- **Persistence:** after a restart in Render, the reviewed rows and the cached answers are still there.
