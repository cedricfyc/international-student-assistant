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
They were sourced from a query to ChatGPT for 100 common questions posed by international students in Germany, along with the ground truth offered by the larger model (ChatGPT). The refusal system was not fully implemented and relied on a system prompt and reminder prompt to the qwen3.5-4B model.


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
    - Correctness
    - Coverage
    - Consistency
    - Groundedness
    - Relevance
- **Citation coverage**: Measures the percentage of generated answers containing at least one valid citation.
- **Success rate**: Measures how many of most common questions could be answered and unanswerable questions were refused

---

## Evaluation Results


The evaluation results were classified differently for each dataset as their nature differs.

---


### 100 Questions Dataset

- **Inference time per question type/question**:
- **Refusal rate**:
- **Response metrics**
    - Mean correctness
    - Mean coverage
    - Mean consistency
    - Mean groundedness
    - Mean relevance
- **Success rate**: 88 %
**Note**: Of the 12 % questions to the student assistant that did not yield the expected response, th

### Major Findings

The following can deduced from the testing conducted:
- Only 3 unanswerable out of 20 were actually answered

---

### 60 Questions Dataset

- **Inference time per question type/question**:
- **Refusal rate**:
- **Response metrics**
    - Mean correctness
    - Mean coverage
    - Mean consistency
    - Mean groundedness
    - Mean relevance
- **Success rate**: 88 %
**Note**: Of the 12 % questions to the student assistant that did not yield the expected response, th


---

### Major Findings

The following can deduced from the testing conducted:
- Only 3 unanswerable out of 20 were actually answered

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

Majority of the failures of the student assistant to answer were due to the lack of and possibly due to the generative model's low size (i.e. qwen3.5-4B)


---

### Test Case #4

**Unanswerable Question**: Has my employer already registered me with the tax office and social-insurance providers?

**Ground truth**: I don't have enough information to answer that.

**Response**: "Based on the provided context, **yes**, if you are employed by a company, your employer is responsible for registering and handling these matters on your behalf:\n\n*   **Tax Office:** Your employer automatically deducts income tax (wage tax), solidarity surcharge, and church tax from your gross salary and transfers these payments to the tax office. You generally do not need to worry about this initially.\n*   **Social Insurance:** If you take up a job, your employer needs to register you with the social security system. Upon registration, you will automatically receive a social security certificate via post.\n\n**Missing Information:**\nThe provided text does not explicitly state whether your employer has *already* completed this registration for you at the time of your inquiry. It only describes the process and the employer's obligation to do so once you take up employment.<|im_end|>\n<|endoftext|>"


---
