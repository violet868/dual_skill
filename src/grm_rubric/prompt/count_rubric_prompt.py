def rubric_select_prompt(query, merged_rubric_str, response_1, response_2):

    return f"""Given a predefined set of evaluation rubrics, identify a small subset of most critical rubrics for assessing alignment with the user’s intent.

### Important Instructions:
- Do NOT be biased toward earlier or later rubrics in the list.
- You MUST consider ALL rubrics before making a decision.
- Select ONLY the rubrics that are truly critical (avoid selecting everything).
- Do NOT perform any evaluation, judgment, or comparison of the responses.

### Selection Constraint:
- Select ONLY rubrics that directly relate to the core intent of the query or would significantly affect which response is judged better.
- Do NOT modify, summarize, merge, or rephrase any rubric.
- Do NOT invent new rubrics.
- Each rubric in the predefined set of evaluation rubrics is formatted as: Rubric Name: Explanation. Do NOT select only the rubric name. Do NOT select only part of the explanation.

### Input:

### [User Question]:
{query}

[The Start of Assistant A's Answer]:
{response_1}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]:
{response_2}
[The End of Assistant B's Answer]

[The Start of rubrics]:
{merged_rubric_str}
[The End of rubrics]

### Output Format:
1. Rubric name: Explanation
2. Rubric name: Explanation
...

Please output a small subset of most critical rubrics:
"""

def build_example_context_with_rubric(right_rubric_data):
    instruction = right_rubric_data["paired_data"]["query"]["text_content"]
    rubric = right_rubric_data["rubric"]
    assert right_rubric_data["answer"] in [0, 1]
    if right_rubric_data["answer"] == 0:
        response_1 = right_rubric_data["paired_data"]["chosen"]["text_content"]
        response_2 = right_rubric_data["paired_data"]["rejected"]["text_content"]
    else:
        response_1 = right_rubric_data["paired_data"]["rejected"]["text_content"]
        response_2 = right_rubric_data["paired_data"]["chosen"]["text_content"]

    assistant_output = right_rubric_data["icl_conversation"][1]
    assert assistant_output["role"] == "assistant"
    output = assistant_output["content"]
    
    return f"""
====================
### BEGIN EXAMPLE

### Input:

Instruction:
{instruction}

Rubric:
{rubric}

Response A:
{response_1}

Response B:
{response_2}

### Output:
{output}

### END EXAMPLE
====================
"""



# def n_rubric_judge_prompt(query, rubric, response_a, response_b):
#     return f"""
# You are an objective, impartial, and unbiased evaluator.

# Your task is to compare **Response A** and **Response B** based on the given instruction and rubric.

# Follow these steps:

# ### Step 1: Evaluate Each Response
# - Assess whether each response satisfies the rubric.
# - Provide reasoning or evidence from the response to support your evaluation.

# ### Step 2: Make a Final Decision
# Based on your analysis, determine which response is better overall, giving appropriate weight to the critical criteria. Explain your reasoning clearly before giving the final verdict.

# ### Output format:
# The analysis...
# The final verdict is [[A]] or [[B]].

# ### Input:

# Instruction:
# {query}

# Rubric:
# {rubric}

# Response A:
# {response_a}

# Response B:
# {response_b}

# Please provide your analysis and final verdict:
# """




def n_rubric_judge_prompt(query, rubric, response_a, response_b):
    return f"""
You are an objective, impartial, and unbiased evaluator.

Your task is to compare **Response A** and **Response B** based ONLY on the given instruction and rubric.

### Important Instructions:
- You MUST evaluate both responses strictly based on the provided rubric.
- Do NOT use any other criteria or prior knowledge.
- Focus only on how well each response satisfies this rubric.

### Step 1: Evaluate Each Response
- Assess whether each response satisfies the rubric.
- Provide reasoning or evidence from the response to support your evaluation.

### Step 2: Make a Final Decision
- Based ONLY on the rubric, determine which response better satisfies it.
- If both responses are equally good or equally poor under this rubric, choose the one that better aligns with it overall.

### Output format:
The analysis...
The final verdict is [[A]] or [[B]].

### Input:

Instruction:
{query}

Rubric:
{rubric}

Response A:
{response_a}

Response B:
{response_b}

Please provide your analysis and final verdict:
"""


def icl_rubric_judge_prompt(example_context, query, rubric, response_1, response_2):
    return f"""
You are an objective, impartial, and unbiased evaluator.

Your task is to compare **Response A** and **Response B** based ONLY on the given instruction and rubric.

### Important Instructions:
- You MUST evaluate both responses strictly based on the provided rubric.
- Do NOT use any other criteria or prior knowledge.
- Focus only on how well each response satisfies this rubric.

### Step 1: Evaluate Each Response
- Assess whether each response satisfies the rubric.
- Provide reasoning or evidence from the response to support your evaluation.

### Step 2: Make a Final Decision
- Based ONLY on the rubric, determine which response better satisfies it.
- If both responses are equally good or equally poor under this rubric, choose the one that better aligns with it overall.

### Output format:
The analysis...
The final verdict is [[A]] or [[B]].

{example_context}

### Now evaluate the following:

### Input:

Instruction:
{query}

Rubric:
{rubric}

Response A:
{response_1}

Response B:
{response_2}

Please provide your analysis and final verdict:
"""


def build_example_context(icl_data):
    query = icl_data["paired_data"]["query"]["text_content"]
    assert icl_data["answer"] in [0, 1]
    if icl_data["answer"] == 0:
        response_1 = icl_data["paired_data"]["chosen"]["text_content"]
        response_2 = icl_data["paired_data"]["rejected"]["text_content"]
    else:
        response_1 = icl_data["paired_data"]["rejected"]["text_content"]
        response_2 = icl_data["paired_data"]["chosen"]["text_content"]

    assistant_output = icl_data["icl_assistant_output"]
    assert isinstance(assistant_output, str)    
    return f"""
Here is an example.
====================
### BEGIN EXAMPLE

### Input:

[User Question]:
{query}

[The Start of Assistant A's Answer]:
{response_1}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]:
{response_2}
[The End of Assistant B's Answer]

### Output:
{assistant_output}

### END EXAMPLE
====================
"""

def build_pairwise_judge_prompt_fennec_v0_icl(example_context, query, response_1, response_2):
    
    return f"""You are an objective, impartial, and unbiased content evaluator. Given a user query and two candidate assistant responses, produce a rigorous, evidence-based comparison and a single final verdict indicating which response better fulfills the user’s intent.

### Important constraints (must follow exactly):
1. Work only from the provided, (Assistant A), and (Assistant B). Do not introduce outside facts or assumptions.
2. Output only the structured block described below and nothing else (no preamble, no postscript).
3. Use exactly three evaluation criteria (no more, no fewer). The criteria must be distinct (non-overlapping) and focused on observable differences between the two responses.
4. For each criterion, provide: A short name, A one-sentence explanation of what it measures and why it matters. Each of analyses must explicitly identify the response’s strengths AND weaknesses, especially the concrete defects relevant to that criterion.
5. In each analysis: When pointing out a defect, explain why it is a defect with respect to the criterion (e.g., “fails to answer X”, “contradicts user intent”, “includes factual error”, “provides irrelevant content”). If a response lacks relevant content, clearly state: “Response A/B lacks evidence for X.” Every Judge analysis must include: (a) what works, (b) what fails, (c) concrete evidence, and (d) criterion-based impact. 
6. After the three criteria blocks, give a single final verdict line containing exactly [[A]] or [[B]] (choose the response that better meets the query overall).

### Required output format (produce exactly this structure — replace placeholders with real content):
Reasoning Step xxx.\nThe final verdict is [[A]] or [[B]]

{example_context}

### Input:

[User Question]:
{query}

[The Start of Assistant A's Answer]:
{response_1}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]:
{response_2}
[The End of Assistant B's Answer]

Please output your analysis and final verdict:"""