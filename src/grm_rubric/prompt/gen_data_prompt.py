def gen_query(rubric):
    return f"""
You are generating synthetic user queries for training a model.

You are given an evaluation rubric describing how answers will be judged.

Your goal is to infer the underlying task and generate diverse realistic user queries that could lead to responses evaluated with this rubric.

## Step 1 — Understand the rubric

Infer the underlying task behind the rubric.

Summarize:

Task:
What type of output the user wants.

Content:
Key information that should appear in the response.

Style:
Tone or writing style.

Format:
Structural or formatting constraints.

or any other important evaluation dimensions.

## Step 2 — Generate diverse queries

Generate 5 different realistic user queries for this task.

Diversity requirements:
- Use different wording and phrasing
- Use different levels of specificity
- Vary sentence structure
- Vary the style of request (casual / professional / short / detailed)

Important rules:
- Queries must correspond to the inferred task.
- Do NOT copy sentences from the rubric.
- The query should sound like something a real user might write.
- The query should implicitly require most rubric criteria.
- Each query should be meaningfully different from the others, avoid minor paraphrases.

## Output format

<analysis>...</analysis>
<query>...</query>
<query>...</query>
<query>...</query>
<query>...</query>
<query>...</query>

## Input

Rubric:
{rubric}

Please output the analysis and queries:
"""

def rubric_gen_prompt_simplied(query):
    return f"""
You are an expert in generating evaluation rubrics for comparing AI responses.
Given a user request and two candidate responses, your task is to generate a small set of the most important evaluation criteria that can effectively distinguish the quality of the two responses.
The rubric will later be used by a reward model to judge which response better satisfies the request.

### Input

User Request:
{query}

Please output the evaluation rubric for comparing the two responses.
"""