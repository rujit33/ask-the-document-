# Take-home task: Ask the Documents

**Matat, Junior AI Developer selection**

**Deadline: Tuesday 15 December 2026, 11:59 PM Nepal time**

Thank you for applying. This task replaces the first technical interview. Everyone on the shortlist gets the same task and the same documents.

## 1. The situation

At Matat we build Shopify apps and build and maintain Shopify stores for our clients. Store owners often ask for the same thing: an assistant that answers shoppers' questions from the store's own policies, without making things up. This task is a small version of that.

Tavor Trail Gear is a made-up online store that sells outdoor equipment. Its help-centre content is in the `documents/` folder: 6 documents in English and 6 in Hebrew. The Hebrew documents are not translations of the English ones. Each document covers a different topic.

Customers ask questions in English or in Hebrew. Your job is to build a small service that answers those questions using only these documents, and shows where each answer came from.

We chose Hebrew on purpose, because many of the stores we work with sell in Hebrew. You do not need to read Hebrew to do this task. `questions.json` gives you an English translation and the expected answer for every question, so you can check your results.

## 2. What to build

A Python service built with FastAPI, with one endpoint.

**Request**

```
POST /ask
Content-Type: application/json

{ "question": "How much does standard delivery cost?" }
```

**Response**

```json
{
  "answer": "Standard delivery costs 25 NIS.",
  "answerable": true,
  "sources": [
    {
      "document": "en_02_shipping_policy.md",
      "passage": "Standard delivery ... Costs 25 NIS."
    }
  ]
}
```

Rules for the response:

- `answer`: a short answer, in the same language as the question.
- `answerable`: `false` when the documents do not contain the answer. In that case `answer` should say so, and must not guess.
- `sources`: the passages your system used, best first, 5 at most. `document` is the file name. `passage` is the text of the chunk.

Please keep these field names exactly. We test every submission with the same script.

## 3. The three levels

| Level | What it means | Required? |
|---|---|---|
| 1. Core | The service runs. English questions return the right answer with the right source document. | Yes |
| 2. Hebrew | Hebrew questions return the right answer from the right Hebrew document. An English question whose answer exists only in a Hebrew document also works. | Expected |
| 3. Stretch | Pick **one**: (a) an evaluation script that runs all questions in `questions.json` and prints a score, (b) a reranking step, with a before and after comparison, (c) a Dockerfile so the service starts with one command. | Optional |

A clean Level 1 and 2 is worth more than a rushed Level 3.

One of the six questions in `questions.json` cannot be answered from the documents. A good system says it does not know.

## 4. Technical rules

- **Language:** Python 3.10 or newer, with FastAPI.
- **Models and tools:** any embedding model, any vector store, any LLM. The choice is part of the task, so explain it.
- **Cost:** free options only. Use a free API tier (for example Gemini or Groq) or a local model (for example through Ollama). Do not pay for anything.
- **Hardware:** it must run on a normal laptop without a GPU.
- **Keys:** never commit an API key. Read keys from environment variables and include a `.env.example` that lists the variable names. We will use our own keys to run your code.
- **AI coding assistants:** allowed. You must be able to explain every part of your code in the follow-up interview.
- **Work alone.** No pair or group submissions.

## 5. What your repository must contain

1. The code.
2. `requirements.txt` or `pyproject.toml`.
3. `.env.example`.
4. A `README.md` with these sections:
   - **Setup and run:** the exact commands, from a fresh clone to a working `/ask` call. Aim for five commands or fewer.
   - **Design:** which embedding model, vector store and LLM you used, how you split the documents into chunks, and why.
   - **Results:** a table with your system's answer for each of the 6 questions in `questions.json`, and whether it was correct.
   - **Decision log:** three decisions you made, and one thing you tried that did not work. Write this part yourself, in your own words. A few honest sentences each is enough.
   - **Limitations:** what you would improve with more time.
   - **Time spent:** roughly how many hours.

Commit as you go. We look at the git history, so please do not upload everything in one commit at the end.

## 6. How to submit

1. Push your work to a **public** GitHub repository.
2. **Reply to the email that brought you this task** with the repository link, before the deadline.

Commits made after the deadline are not counted. Late submissions are not reviewed.

If you plan to do the task, please reply to the email by **Friday 11 December** to confirm, so we know who to expect.

## 7. How we score it

| Area | Points |
|---|---|
| Runs from your README without fixes | 2 |
| English questions: right answer and right source | 2 |
| Hebrew questions: right answer and right source | 2 |
| Says "not in the documents" instead of guessing | 1 |
| Code quality and git history | 1 |
| README and decision log | 1 |
| Stretch item | 1 |
| **Total** | **10** |

We also run a few extra questions that are not in `questions.json`. A system that is tuned only for the six sample questions will lose points there.

## 8. What happens next

Candidates who score 6 or more are invited to our office to present their work. You present what you built to our team, we talk through the project together, and you make one small change live.

The presentation is an important part of the evaluation. We want to see how you explain your own product and stand behind the decisions you made, so build something you will be proud to show.

## 9. Time

The task is designed to take about 6 to 8 hours. You have several days so that you can fit it around your other commitments. We do not expect a week of work.

## 10. Questions

Reply to the task email with your question. We accept questions until **Sunday 13 December, 5:00 PM Nepal time**. If an answer matters for everyone, we send it to all candidates.

## 11. Fair use

This task is only used to evaluate your application. Tavor Trail Gear and its documents are invented for this exercise. We will not use your code for any other purpose.

## Files in this pack

```
README.md          this brief
questions.json     6 sample questions with expected answers
documents/
  en_01_company_overview.md
  en_02_shipping_policy.md
  en_03_returns_and_refunds.md
  en_04_warranty.md
  en_05_summit_club.md
  en_06_tent_care_guide.md
  he_01_branches_and_pickup.md
  he_02_payments.md
  he_03_repair_lab.md
  he_04_gear_rental.md
  he_05_customer_service.md
  he_06_workshops_and_hikes.md
```

All files are UTF-8. Hebrew is written right to left, so the Hebrew files may look unusual in some editors. That is normal.

Good luck. We look forward to seeing what you build.
