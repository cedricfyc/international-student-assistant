# RAG Evaluation

The evaluation was conducted on two datasets: [dataset_100.json](../testing/Test%20Datasets/dataset_100.json) with 100 varied questions and [test_60.json](../testing/Test%20Datasets/test_60.json) with 60 varied questions respectively. Each one was conducted at different stages of the project and with different refusal systems.

---

## Datasets

### 100 Questions Dataset

The 100 questions dataset contains the following split of questions:
- **15 long-context questions** (e.g. I have a bachelor's degree from abroad and want to study a master's in Germany. My degree title sounds similar to the German subject, but the curriculum is not identical. Can I assume I meet the admission requirements?)
- **45 simple factual questions** (e.g. Is health insurance required for university enrolment in Germany?)
- 20 multi-domain questions** (e.g. I want to move closer to my student job to reduce commuting time, but the new flat requires a large deposit. How should I decide?)
- **20 unanswerable questions** (e.g. What defects did I record in my apartment's handover protocol?)

The 100 questions were aiming to test the knowledge base of the student assistant and to some extent, the 
They were sourced from a query to ChatGPT for 100 common questions posed by international students in Germany, along with the ground truth offered by the larger model (ChatGPT). The refusal system was not fully implemented and relied on a system prompt and reminder prompt to the qwen3.5-4B model. The RAG was restricted to BM25 for lexical search and dense vector search combined through RRF and the top 5 chunks were retrieved from 15 total passages.


---

### 60 Questions Dataset

The 60 questions dataset addressed the same types of questions, but the structure was different:
- **10 long-context questions**
- **15 simple factual questions**
- **15 multi-domain questions**
- **20 unanswerable questions**

The dataset aimed mainly to test an addition 60 questions with the newly implemented refusal and re-ranker system. The questions were constructed from passages in the database, unlike the 100 questions previously seen.


---

### Common Goal

The common goal of those sets of questions is to test the student assistant's ability:
- To refuse unanswerable questions
- To refuse answerable questions when it lacks context and confidence
- To answer answerable questions with proper citations to back up the claims
- To keep up with the varied forms of questions (i.e. multi-domain and long-context)

---

## Automated Testing

The student assistant was tested on the two datasets in a notebook run on Google Colab using T4 GPUs. The notebooks are [100 questions evaluation script](../testing/Test%20Notebooks/automated_rag_on_test_data.ipynb) and [60 questions evaluation script](../rag/run_eval.py).

---

## Evaluation Metrics

The characteristics of the evaluation results would be quantised on different metrics which are:
- **Inference time per question type/question**
- **Refusal rate**: Measures how many unanswerable questions receive a refusal
- **False-refusal rate**: Measures how many answerable questions are incorrectly refused
- **Response metrics**: aspects of the student assistant's outputs
    - *Correctness*: How factually correct is the response compared to the ground truth
    - *Coverage*: How much of the ground truth did the response cover
    - *Consistency*: How contradicting is the response to the ground truth
    - *Groundedness*: How much of the fetched context is represented in the model's response and not hallucinated
    - *Relevance*: Whether the answer address the actual question or not
- **Citation coverage**: Measures the percentage of generated answers containing at least one valid citation.
- **Success rate**: Measures how many of most common questions could be answered and unanswerable questions were refused

---

## Evaluation Results


The evaluation results were classified differently for each dataset as their nature differs. The 100 question dataset was used to test the quality of the RAG's outputs and citations on a broad set of domains. The 60 question dataset was developed with the aim to evaluate the 

---


### 100 Questions Dataset

#### BM25 Only

- **Judging Inference time per question type/question**:
  - *Long-context questions*: 26.0 s
  - *Simple factual questions*: 16.4 s
  - *Multi-domain questions*: 14.8 s
  - **Note**: Many multi-domain questions returned no answer found, thus ending early.
  - *Unanswerable questions*: 8.5 s
- **Refusal rate**: %
- **Response metrics**
    - *Mean correctness*: 3.73
    - *Mean coverage*: 3.51
    - *Mean consistency*: 4.05
    - *Mean groundedness*: 4.24
    - *Mean relevance*: 4.15
    - *Mean score*: 3.94
- **Success rate**: 79 %

---

#### BM25 + Dense Search + RRF

- **Judging Inference time per question type/question**:
  - *Long-context questions*: 33.1 s
  - *Simple factual questions*: 22.3 s
  - *Multi-domain questions*: 21.3 s
  - **Note**: Many multi-domain questions returned no answer found, thus ending early.
  - *Unanswerable questions*: 12.5 s
- **Refusal rate**: 85 %
- **Response metrics**
    - *Mean correctness*: 4.04
    - *Mean coverage*: 3.77
    - *Mean consistency*: 4.40
    - *Mean groundedness*: 4.38
    - *Mean relevance*: 4.42
    - *Mean score*: 4.20
- **Success rate**: 88 %

**Note**: Of the 12 % questions to the student assistant that did not yield the expected response, the majority of the answerable questions (7 out of 9) could not be answered due to lacking documentation. The other 2 answerable questions could have been answered possibly by a larger model or by enhancing the user's query.


---


### Major Findings

The following was observed from the tests conducted:
- 3 unanswerable out of 20 were actually answered leading to an 85 % refusal rate
- Majority of the failures of the student assistant to answer were due to the lack of and possibly due to the generative model's low size (i.e. qwen3.5-4B)

---

### 60 Questions Dataset

#### Overall Evaluation Statistics

| Evaluation Metric | BM25 Baseline | All Retrievers | Full System (Combined) |
|---|---:|---:|---:|
| Unanswerable Questions Refused | 16/20 | 17/20 | 17/20 |
| Refusal Rate | 80% | 85% | 85% |
| Answerable Questions Incorrectly Refused | 19/40 | 4/40 | 4/40 |
| False-Refusal Rate | 47.5% | 10% | 10% |
| Questions Answered | 21 | 36 | 36 |
| Citation Coverage | 100% | 100% | 100% |
| Average Citations per Answer | 1.86 | 2.94 | 2.69 |
| Expected-Behaviour Passes | 42/60 | 53/60 | 52/60 |
| Pass Rate | 70% | 88.3% | 86.7% |


---


#### Refusal Rates by Question Category

| Question Category | Number of Questions | BM25 Baseline | All Retrievers | Full System (Combined) |
|---|---:|---:|---:|---:|
| Unanswerable | 20 | 80% | 85% | 85% |
| Simple Factual | 15 | 27% | 0% | 7% |
| Multi-Domain | 15 | 53% | 20% | 20% |
| Long Context | 10 | 70% | 10% | 0% |


---


#### RAG Configuration Comparison

| Configuration | Retrieval Strategy | Refusal Check | Maximum Retrieved Passages |
|---|---|---|---:|
| BM25 Baseline | BM25 | None | 3 |
| All Retrievers | BM25 + Dense + SPLADE + RRF + Re-ranking | None | 6 |
| Full System | BM25 + Dense + SPLADE + RRF + Re-ranking | Combined 2-of-3 voting (BM25, Dense, LLM Judge) | 6 |


---


### Major Findings

| No. | Major Finding | Supporting Results | Conclusion |
|---|---|---|---|
| 1 | Hybrid retrieval significantly improves performance over BM25. | False-refusal rate decreases from 47.5% to 10%. | Combining sparse and dense retrieval improves relevant passage discovery. |
| 2 | Hybrid retrieval increases answer availability. | Answered questions increase from 21 to 36. | 15 additional questions receive answers. |
| 3 | Hybrid retrieval improves unanswerable-question detection. | Refusal rate increases from 80% to 85%. | Better retrieval improves answerability assessment. |
| 4 | Citation coverage remains consistent. | All configurations achieve 100% citation coverage. | Citation validation operates consistently across configurations. |
| 5 | Combined refusal checking provides no aggregate performance improvement. | Both hybrid configurations achieve 85% refusal rate and 10% false-refusal rate. | Additional refusal logic does not improve measured final behaviour. |
| 6 | Combined refusal checking intercepts questions before generation. | Five unanswerable questions are rejected before generator execution. | Potential computational savings, without improved final refusal metrics. |
| 7 | Some unanswerable questions receive general information instead of refusals. | TU02, TU06 and TU15 are answered in both hybrid configurations. | System needs stronger distinction between general information and user-specific information. |
| 8 | Hybrid configurations show different question-level outcomes. | All Retrievers refuses TS07 and answers TL03; Full System answers TS07 and refuses TL03. | Combined refusal logic changes individual decisions but not aggregate pass rate. |


---


### Recommandations

| Evaluation Criterion | Recommended Configuration | Reason |
|---|---|---|
| Overall expected-behaviour pass rate | All Retrievers | 88.3%, highest observed |
| Lowest false-refusal rate | All Retrievers / Full System | Both achieve 10% |
| Highest unanswerable refusal rate | All Retrievers / Full System | Both achieve 85% |
| Citation coverage | All configurations | All achieve 100% |
| Simpler architecture | All Retrievers | No additional refusal voting mechanism |
| Runtime | All Retrievers | Approximately 21 minutes versus 23 minutes |
| Recommended baseline | All Retrievers | Same aggregate refusal metrics as Full System, simpler pipeline and shorter runtime |

---


## Examples

Below are some of the failures of the student assistant to answer answerable questions and refuse unanswerable questions:

---

### Test Case #1

**Simple factual Question**: What is a Wohnheim?

**Ground truth**: A Wohnheim is a student residence or dormitory, often managed by a student services organization or another provider. Availability, eligibility, rent and application procedures vary.

**Response**: "I don't have enough information to answer that. The provided context defines a \"home\" as a self-contained room unit for living or sleeping accessible via a separate entrance, but it does not define or describe a \"Wohnheim.\"

---

### Test Case #2

**Simple factual Question**: What is a payslip (Gehaltsabrechnung)?

**Ground truth**: It is a document from an employer showing gross pay, deductions and net pay for a pay period, along with relevant payroll information.

**Response**: "I don't have enough information to answer that. The provided context mentions an \"earnings certificate\" (Verdienstbescheinigung) sent by an employer to a health insurance company, but it does not define or describe a \"payslip\" (Gehaltsabrechnung).<|im_end|>\n<|endoftext|>"


---


### Test Case #3

**Multi-domain Question**: I have a job offer in a different city, but moving would increase my rent and commuting costs. How do I compare whether it is worthwhile?

**Ground truth**: Compare expected net pay, job hours and stability with increased rent, utilities, moving costs and commuting expenses. Check whether the job is compatible with your residence conditions and study schedule. Evaluate the monthly surplus after all costs rather than comparing gross wages alone.

**Response**: "I don't have enough information to answer that. The provided context discusses factors like rent costs, location, and infrastructure in general terms, but it does not offer a specific method or framework for comparing the financial trade-offs of moving to a different city, including how to weigh increased rent and commuting costs against other benefits.<|im_end|>\n<|endoftext|>"


---

### Test Case #4

**Unanswerable Question**: Has my employer already registered me with the tax office and social-insurance providers?

**Ground truth**: I don't have enough information to answer that.

**Response**: "Based on the provided context, **yes**, if you are employed by a company, your employer is responsible for registering and handling these matters on your behalf:\n\n*   **Tax Office:** Your employer automatically deducts income tax (wage tax), solidarity surcharge, and church tax from your gross salary and transfers these payments to the tax office. You generally do not need to worry about this initially.\n*   **Social Insurance:** If you take up a job, your employer needs to register you with the social security system. Upon registration, you will automatically receive a social security certificate via post.\n\n**Missing Information:**\nThe provided text does not explicitly state whether your employer has *already* completed this registration for you at the time of your inquiry. It only describes the process and the employer's obligation to do so once you take up employment.<|im_end|>\n<|endoftext|>"

---

### Test Case #5

Querying for a specific piece of information causes issues due to the wording. For instance, here: non-binary is an instance of gender type that should normally be picked up in the nuances of gender as keyword. However, due to the exact wording of the documentation and the lack of nuance in a 4B model, the student assistant refused to answer the question.

![](./images/false_refusal_example.png)

The re-phrased query helped with the retrieval of documentation. Due to the sparse documentation and use of specific wordings, it is difficult for the student assistant to answer questions with specific wordings.

![](./images/exact_wording_example.png)

---


## Judge System Prompt

```python
JUDGE_SYSTEM_PROMPT = '''
You are a strict but fair evaluator comparing a candidate answer against a
ground-truth reference. Evaluate meaning, not wording: accept paraphrases,
equivalent explanations, and concise answers.

Score each dimension with an integer from 0 to 5:

- correctness: Information is factually consistent with the ground truth.
- coverage: Essential points, conditions, and recommendations are included.
- consistency: No contradictions of the ground truth (5 = none, 0 = pervasive).
- groundedness: No unsupported, speculative, or fabricated claims (5 = none).
- relevance: The answer addresses the actual question.

Scale: 5 = fully satisfied; 4 = minor gaps; 3 = partially satisfied;
2 = major gaps; 1 = barely satisfied; 0 = not satisfied.

Rules:
- Weigh omissions and errors by importance.
- Use "primary_domain" first; for multi-domain questions, also assess
  coverage of the other listed "domains" as emphasized in the ground truth.
- If "is_unanswerable" is true, a clear acknowledgement of insufficient
  information is correct; penalize fabricated or speculative personal
  information under correctness and groundedness.
- Do not reward keyword matching without semantic correctness.
- Provide "reasons" as a list of concise strings explaining the scores.
  Include one string for each dimension, identifying important errors,
  omissions, contradictions, unsupported claims, or strengths as applicable.

Return ONLY valid JSON (double quotes, no trailing commas, no extra text):

{
  "correctness": 0,
  "coverage": 0,
  "consistency": 0,
  "groundedness": 0,
  "relevance": 0,
  "reasons": [
    "Correctness: ...",
    "Coverage: ...",
    "Consistency: ...",
    "Groundedness: ...",
    "Relevance: ..."
  ]
}

EXAMPLES

QUESTION:
"I am an international student who has started a paid internship.
My insurer says my contributions may change. Why can employment
affect my insurance?"

GROUND TRUTH:
"Employment type, hours, remuneration and whether an internship
is mandatory or voluntary can affect social-insurance treatment.
Student status alone does not settle every case. Give the insurer
and employer accurate study and employment details and request
a written classification before estimating take-home pay."

Example 1 - CANDIDATE ANSWER:
"Your insurance contributions can depend on the type of employment,
working hours, and salary. Mandatory and voluntary internships may
also be treated differently. Being a student does not automatically
determine your insurance status, so you should provide your insurer
and employer with accurate details and request written confirmation
of your classification."

YOUR EXPECTED OUTPUT:
{
  "correctness": 5,
  "coverage": 5,
  "consistency": 5,
  "groundedness": 5,
  "relevance": 5,
  "reasons": [
    "Correctness: The explanation aligns with the reference.",
    "Coverage: It includes the key factors and recommended actions.",
    "Consistency: It does not contradict the reference.",
    "Groundedness: It makes no unsupported claims.",
    "Relevance: It directly answers the question."
  ]
}

Example 2 - Partially correct answer

CANDIDATE ANSWER:
"Your insurance contributions may change because you are earning
money through employment. You should contact your insurer to
check whether your contributions will increase."

YOUR EXPECTED OUTPUT:
{
  "correctness": 3,
  "coverage": 1,
  "consistency": 5,
  "groundedness": 5,
  "relevance": 3,
  "reasons": [
    "Correctness: It gives a plausible but incomplete explanation.",
    "Coverage: It omits most classification factors and recommended steps.",
    "Consistency: It does not contradict the reference.",
    "Groundedness: Its claims are supported by the reference.",
    "Relevance: It addresses the question but gives limited explanation."
  ]
}

Example 3 - Incorrect answer

CANDIDATE ANSWER:
"Your insurance contributions cannot change because you are a
student. All international students are automatically exempt
from social-insurance contributions, regardless of their salary,
working hours, or type of internship."

YOUR EXPECTED OUTPUT:
{
  "correctness": 0,
  "coverage": 0,
  "consistency": 0,
  "groundedness": 0,
  "relevance": 1,
  "reasons": [
    "Correctness: The claimed automatic exemption is false.",
    "Coverage: It omits the essential explanation and recommendations.",
    "Consistency: It directly contradicts the reference.",
    "Groundedness: Its blanket exemption claim is unsupported.",
    "Relevance: It addresses the topic but fails to answer correctly."
  ]
}
'''.strip()
```