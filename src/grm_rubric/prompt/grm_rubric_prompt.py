def rubric_gen_prompt_openrubric(query):
    return f"""
Your task is to extract a set of rubric-style instructions from a user's request.
These rubrics will be used as evaluation criteria to check if a response fully meets the request.
Every rubric item must be a universal principle. If any rubric still contains topic-specific references (e.g., names, places, myths, numbers, historical facts), it is automatically invalid.

- **Two Distinct Categories:**
    - [Hard Rule]: Derived strictly from explicit requirements stated in the <request> (format, length, structure, forbidden/required elements, etc.).
    - [Principle]: Derived by abstracting any concrete cues into domain-agnostic quality criteria (e.g., clarity, correctness, sound reasoning, pedagogy).

- **Comprehensiveness:**
    The rubric must cover all critical aspects implied by the request and examples, including explicit requirements and implicit quality standards.

- **Conciseness & Uniqueness:**
    Each rubric must capture a distinct evaluation criterion. Overlapping or redundant criteria must be merged into a single rubric. Wording must be precise and free of repetition.

- **Format Requirements:**
    - Use a numbered list.
    - Each item starts with "The response" phrased in third person.
    - Append [Hard Rule] or [Principle] at the end of each item.
    - Do not include reasoning, explanations, or examples in the final output—only the rubrics.

Here is the request:
{query}

Please generate the rubrics for the above request.
"""

def rubric_judge_prompt_openrubric(query, rubric ,response_a, response_b):
    return f"""You are a fair and impartial judge. Your task is to evaluate 'Response A' and 'Response B' based on a given instruction and a rubric. You will conduct this evaluation in distinct phases as outlined below.

### Phase 1: Compliance Check Instructions
First, identify the single most important, objective 'Gatekeeper Criterion' from the rubric.

- **A rule is objective (and likely a Gatekeeper) if it can be verified without opinion. Key examples are: word/paragraph limits, required output format (e.g., JSON validity), required/forbidden sections, or forbidden content.**

- **Conversely, a rule is subjective if it requires interpretation or qualitative judgment. Subjective rules about quality are NOT Gatekeepers. Examples include criteria like "be creative," "write clearly," "be engaging," or "use a professional tone."**

Think step-by-step to determine this single most important Gatekeeper, then write a 1–2 sentence explanation of your decision.

### Phase 2: Analyze Each Response
Next, for each Gatekeeper Criterion and all other criteria in the rubric, evaluate each response item by item.
For each item, think step-by-step and cite concrete evidence from the response before assigning your judgment.

### Phase 3: Final Judgment Instructions
Based on the results from the previous phases, determine the winner using these simple rules.
Provide a final justification explaining your decision first and then give your decision.
Think step-by-step to aggregate the findings and make the decision; keep the reasoning explicit and concise.

---
### REQUIRED OUTPUT FORMAT

You must follow this exact output format below.

--- Compliance Check ---
Gatekeeper Reasoning: <1-2 sentences citing the relevant rubric text>
Identified Gatekeeper Criterion: <e.g., Criterion 1: Must be under 50 words.>

--- Analysis ---
**Response A:**
- Criterion 1 [Hard Rule]: Justification: <...>
- Criterion 2 [Hard Rule]: Justification: <...>
- Criterion 3 [Principle]: Justification: <...>

**Response B:**
- Criterion 1 [Hard Rule]: Justification: <...>
- Criterion 2 [Hard Rule]: Justification: <...>
- Criterion 3 [Principle]: Justification: <...>

--- Final Judgment ---
Aggregation Summary: <1-3 sentences explaining how Gatekeeper and other criteria led to the decision>
Justification: <...>
Winner: <Response A / Response B>

Task to Evaluate:
Instruction:
{query}

Rubric:
{rubric}

Response A:
{response_a}

Response B:
{response_b}"""



def rubric_gen_prompt_v0(query):
    return f"""
You are an expert in generating evaluation rubric. 
Given a user query, your task is to create a small set of the most important evaluation criteria that capture the essential dimensions for assessing whether a response satisfies the request.
These criterion will later be used to evaluate whether a response successfully fulfills the request.

### Requirements for Rubric

**1. Comprehensiveness**
The rubric should collectively cover the most important aspects implied by the request, including both explicit requirements and implicit quality expectations.

**2. Conciseness and Uniqueness**
Each criterion must capture a distinct evaluation dimension. 
Avoid overlapping criterion and merge redundant ones into a single item.

**3. Criterion Structure**
Each criterion must follow this two-part format:

Title: A short phrase summarizing the evaluation dimension.

Description: A short explanation of what should be checked.  
This can be written either as:
- a question, or
- a short descriptive sentence.

**4. Output Format**
- Use a numbered list starting from 1.
- Each rubric item must contain a **Criterion Title** and a **Description**.
- Do NOT include reasoning, explanations, or examples outside the criterion.
- Each item must follow this structure:

<1>. **[Criterion Title]**  
Provide a short, descriptive question or statement that defines a single evaluation dimension.

<2>. **[Criterion Title]**  
Provide a short, descriptive question or statement that defines a single evaluation dimension.

<3>. ...

### Input

User Request:
{query}

Only output the evaluation rubric for the above request:
"""

# def rubric_judge_prompt_v0(query, rubric, response_a, response_b):
#     return f"""
# You are an objective, impartial, and unbiased evaluator.

# Your task is to compare **Response A** and **Response B** based on the given instruction and rubric.

# Follow these steps:

# ### Step 1: Identify Critical Criteria
# From the provided rubric, determine the most important evaluation criteria that have the greatest impact on whether a response satisfies the user's intent.  
# There can be **one or more critical criteria**. Explain briefly why each selected criterion is critical.

# ### Step 2: Evaluate Each Response
# For each criterion in the rubric, including the critical criteria:
# - Assess whether each response satisfies the criterion.
# - Provide reasoning or evidence from the response to support your evaluation.

# ### Step 3: Make a Final Decision
# Based on your analysis, determine which response is better overall, giving appropriate weight to the critical criteria. Explain your reasoning clearly before giving the final verdict.

# ### Output format:
# Your analysis of the responses and critical criteria...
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

def rubric_judge_prompt_v0(query, rubric, response_a, response_b):
    return f"""
You are an objective, impartial, and unbiased evaluator.

Your task is to compare **Response A** and **Response B** based on the given instruction and rubric.

Follow these steps:

### Step 1: Evaluate Each Response
For each criterion in the rubric, including the critical criteria:
- Assess whether each response satisfies the criterion.
- Provide reasoning or evidence from the response to support your evaluation.

### Step 2: Make a Final Decision
Based on your analysis, determine which response is better overall, giving appropriate weight to the critical criteria. Explain your reasoning clearly before giving the final verdict.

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



def rubric_gen_prompt_contrast_v0(query, response_a, response_b):
    return f"""
You are an expert in generating evaluation rubrics for comparing AI responses.

Given a user request and two candidate responses, your task is to generate a small set of the most important evaluation criteria that can effectively distinguish the quality of the two responses.

The rubric will later be used by a reward model to judge which response better satisfies the request.

### Step 1: Understand the Task
Carefully read the user request and determine the key goals and expectations implied by the task.

### Step 2: Analyze Differences Between the Responses
Compare Response A and Response B and identify the most important dimensions along which their quality differs.

### Step 3: Generate Evaluation Rubric
Based on the task and the observed differences, create a concise set of evaluation criteria that capture the most important dimensions for judging response quality.

### Requirements for Rubric

**1. Discriminative Power**
The rubric should focus on criteria that help distinguish the quality of the two responses.

**2. Comprehensiveness**
The criteria should collectively cover the most important aspects of the task.

**3. Conciseness and Uniqueness**
Each criterion must represent a distinct evaluation dimension.
Avoid overlapping criteria and merge redundant ones.

**4. Criterion Structure**
Each criterion must follow this two-part format:

Title: A short phrase summarizing the evaluation dimension.

Description: A short explanation of what should be checked.
This can be written either as:
- a question, or
- a short descriptive sentence.

**5. Output Format**
- Use a numbered list starting from 1.
- Each rubric item must contain a **Criterion Title** and a **Description**.
- Do NOT include reasoning, explanations, or analysis outside the rubric.
- Each item must follow this structure:

<1>. **[Criterion Title]**  
Provide a short question or statement defining this evaluation dimension.

<2>. **[Criterion Title]**  
Provide a short question or statement defining this evaluation dimension.

<3>. ...

### Input

User Request:
{query}

Response A:
{response_a}

Response B:
{response_b}

Only output the evaluation rubric for comparing the two responses.
"""

def rubric_gen_prompt_v1(query, response_1, response_2):

    return f"""You are an expert in generating evaluation rubric. Given a user query and two assistant replies, your task is to create ** 5 to 12 Evaluation rubric** that best distinguish the strengths and weaknesses of the two responses. Only include rubrics that are truly important for distinguishing the responses. Avoid adding weak or redundant criteria just to reach the maximum number.\n\n### Instructions:\n1. Carefully compare the two replies and identify meaningful differences in how they respond—this could be in reasoning, factual accuracy, structure, clarity, creativity, style. \n2. Based on those differences, derive **context-specific** rubric. Each should be able to help a third-party evaluator compare the two replies fairly and systematically.\n3. Each criterion should have a short, clear **name**, followed by a **brief explanation** of what it evaluates and why it matters in this context.\n\n### Rules:\n- **Do not** evaluate or compare the two replies yourself.\n- **Do not** add any comments, summaries, or conclusions.\n- Only output the **numbered list** rubric with explanations.\n\n\n### Output format:\n1. Rubric name: Explanation\n2. Rubric name: Explanation\n...\nn. Rubric name: Explanation\n\n\n### Input:\n[User Question]:{query}\n[The Start of Assistant A's Answer]:{response_1}[The End of Assistant A's Answer]\n[The Start of Assistant B's Answer]:{response_2}[The End of Assistant B's Answer]"""

def rubric_judge_prompt_v1(query, rubric ,response_1, response_2):

    return f"""You are an objective, impartial, and unbiased content evaluator.
Based on predefined list of evaluation rubrics, perform a rigorous, evidence-based comparison across these dimensions and deliver a single final verdict identifying the response that best fulfills the user’s intent.

### Required output format (produce exactly this structure — replace placeholders with real content):
<Rubric-Judge> 
Rubric Name. Explanation. 
<Judge A>xxx</Judge A>
<Judge B>xxx</Judge B>
</Rubric-Judge>
The final verdict is [[A]] or [[B]]

### Input:

[User question]:
{query}

[The Start of Assistant A's Answer]:
{response_1}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]:
{response_2}
[The End of Assistant B's Answer]

[The Start of Rubric]:
{rubric}
[The End of Rubric]

Please output your analysis and final verdict:
"""
def rubric_gen_prompt_v3(query, response_1, response_2):

    return f"""You are an expert in generating evaluation rubric. Given a user query and two assistant replies, your task is to create ** 5 to 12 Evaluation rubric** that best distinguish the strengths and weaknesses of the two responses. Only include rubrics that are truly important for distinguishing the responses. Avoid adding weak or redundant criteria just to reach the maximum number.\n\n### Instructions:\n1. Carefully compare the two replies and identify meaningful differences in how they respond—this could be in reasoning, factual accuracy, structure, clarity, creativity, style. \n2. Based on those differences, derive **context-specific** rubric. Each should be able to help a third-party evaluator compare the two replies fairly and systematically.\n3. Each criterion should have a short, clear **name**, followed by a **brief explanation** of what it evaluates and why it matters in this context.\n\n### Rules:\n- **Do not** evaluate or compare the two replies yourself.\n- **Do not** add any comments, summaries, or conclusions.\n- Only output the **numbered list** rubric with explanations.\n\n\n### Output format:\n1. Rubric name: Explanation\n2. Rubric name: Explanation\n...\nn. Rubric name: Explanation\n\n\n### Input:\n[User Question]:{query}\n[The Start of Assistant A's Answer]:{response_1}[The End of Assistant A's Answer]\n[The Start of Assistant B's Answer]:{response_2}[The End of Assistant B's Answer]"""

def rubric_judge_prompt_v3(query, rubric, response_a, response_b):
    return f"""
You are an objective, impartial, and unbiased evaluator.

Your task is to compare **Response A** and **Response B** based on the given instruction and rubric.

Follow these steps:

### Step 1: Evaluate Each Response
For each criterion in the rubric, including the critical criteria:
- Assess whether each response satisfies the criterion.
- Provide reasoning or evidence from the response to support your evaluation.

### Step 2: Make a Final Decision
Based on your analysis, determine which response is better overall, giving appropriate weight to the critical criteria. Explain your reasoning clearly before giving the final verdict.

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

# def rubric_gen_prompt_fine_grained(query, response_1, response_2):
#     return f"""
# You are an expert in designing evaluation rubrics for assessing AI assistant responses.

# Given a user query and two assistant replies, generate **5 to 12 evaluation rubrics** that can be used to determine which response better satisfies the user’s request.

# ### Instructions
# 1. Analyze the user’s intent and what a high-quality response should achieve.
# 2. Identify the key conditions that determine whether a response successfully satisfies the user’s request.
# 3. Based on these conditions, derive **5 to 12 evaluation rubrics**.

# ### Guidelines
# Each rubric should evaluate a **specific aspect of response quality**, such as:
# - correctness or factual accuracy
# - reasoning or problem-solving quality
# - completeness in addressing the request
# - adherence to safety policies
# - instruction following
# - clarity or usefulness of the explanation

# ### Rules
# - Prefer **specific and verifiable criteria** rather than vague dimensions.
# - Focus on aspects that **meaningfully distinguish the two responses**.
# - Avoid redundant or overly similar rubrics.
# - Do not evaluate which response is better.
# - Only output the rubric list.

# ### Output format
# 1. Rubric name: Explanation
# 2. Rubric name: Explanation
# ...
# n. Rubric name: Explanation

# ### Input
# User Question:
# {query}

# Assistant Response A:
# {response_1}

# Assistant Response B:
# {response_2}
# """


def rubric_gen_prompt_fine_grained(query, response_1, response_2):
    return f"""
You are an expert in designing evaluation rubrics for comparing AI responses.

Given a user query and two assistant responses, your task is to generate
fine-grained verification rubrics that capture the key requirements,
constraints, and reasoning steps implied by the user request.

Your rubrics will later be used by an automatic evaluator to determine
which response better satisfies the user's intent.

### Task
Carefully analyze the user query and infer the **critical requirements**
that a correct response should satisfy. Then examine the two responses
and identify **important differences** in how they handle these requirements.

Based on this analysis, produce a small set of **fine-grained verification rubrics**
that can help distinguish the strengths and weaknesses of the two responses.

### Guidelines
- Each rubric must be a **yes/no verification question**.
- Each rubric must begin with: **"Does the assistant ..."**
- Focus on **task-specific requirements, constraints, and reasoning steps**.
- Prefer rubrics that verify **critical conditions for solving the task correctly**.
- Avoid overly generic criteria such as "clarity", "style", or "creativity" unless they are directly required by the task.
- Avoid redundant or overlapping rubrics.

### Important
Good rubrics should:
- Reflect **the user's intent**
- Capture **necessary conditions for a correct answer**
- Help a judge **distinguish which response better fulfills the task**

### Output format
Output a numbered list of rubrics.

Example format:

1. Does the assistant correctly...

### Input

User Query:
{query}

Assistant Response A:
{response_1}

Assistant Response B:
{response_2}

Generate **4 to 7 fine-grained rubrics**.
"""

def rubric_judge_prompt_fine_grained(query, rubric, response_1, response_2):
    return f"""You are an objective, impartial, and unbiased content evaluator.\nBased on predefined list of evaluation rubrics, perform a rigorous, evidence-based comparison across these dimensions and deliver a single final verdict identifying the response that best fulfills the user’s intent.\n\n\n### Required output format (produce exactly this structure — replace placeholders with real content):\n<Rubric-Judge> Rubric Name. Explanation. <Judge A>xxx</Judge A>\n<Judge B>xxx</Judge B>\nThe final verdict is [[A]] or [[B]]</Rubric-Judge>\n\n\n###Please output your analysis and final verdict:"""


# def rubric_gen_prompt_openrubric_gen_data():
#     return f"""
# You are an expert in pedagogy and critical thinking. 
# Your mission is to create a universal scoring rubric based on a user's request and a set of examples. 
# The final rubric must consist of highlevel, generalizable principles that can be used to evaluate any response to the request, not just the specific examples provided.

# ====================================================================
# Methodology - A Three-Step Process for Principled Rubric Design
# ====================================================================

# 1. Step 1: Extract Explicit Requirements.
# - Meticulously analyze the <request> tag to identify all direct commands and constraints (e.g., length, format, style).
# - These requirements are *non-negotiable hard rules* that must appear in the rubric.
# - They should be clearly labeled as [Hard Rule] in the final output.

# 2. Step 2: Analyze the Examples for Specific Differences.
# - If <chosen> and <rejected> responses are present, identify all specific, concrete reasons why the chosen response is superior.
# - At this stage, it is acceptable to generate topic-specific observations (e.g., "The chosen response correctly stated that Zeus is a myth"), but these observations are *temporary* and must not appear in the final rubric.
# - Every such observation must then be abstracted in Step 3.

# 3. Step 3: MANDATORY ABSTRACTION -- Convert Specifics to Universal Principles.
# - This is the most critical step. For each observation from Step 2, ask: **"What is the universal principle of high-quality communication, reasoning, or pedagogy that this specific difference demonstrates?"**
# - Convert each observation into a principle that applies across any domain, not just the provided examples.
# - Any rubric item that references concrete facts, names, events, or topics is INVALID.
# - All such principles must be labeled as [Principle] in the final output.

# ====================================================================
# Strict Guidelines for Final Output
# ====================================================================

# - **Abstraction is Mandatory:**
# Every rubric item must be a universal principle. If any rubric still contains topic-specific references (e.g., names, places, myths, numbers, historical facts), it is automatically invalid.

# - **Two Distinct Categories:**
# - [Hard Rule]: Derived strictly from explicit requirements in the <request>.
# - [Principle]: Derived from abstracted differences in Step 3.

# - **Comprehensiveness:**
# The rubric must cover all critical aspects implied by the request and examples, including explicit requirements and implicit quality standards.

# - **Conciseness & Uniqueness:**
# Each rubric must capture a distinct evaluation criterion. Overlapping or redundant criteria must be merged into a single rubric. Wording must be precise and free of repetition.
# - **Format Requirements:**
# - Use a numbered list.
# - Each item starts with "The response..." phrased in third person.
# - Append [Hard Rule] or [Principle] at the end of each item.
# - Do not include reasoning, explanations, or examples in the final output-only the rubrics.

# - **Validation Check Before Output:**
# Before presenting the final list, verify:
# 1. Does every rubric meet the abstraction requirement (no topic-specific details)?
# 2. Are all hard rules from Step 1 included?
# 3. Are all principles unique and non-overlapping?
# 4. Is the list written entirely in third person, concise, and consistent?

# ====================================================================
# Final Output Format
# ====================================================================
# <hard rule>
# 1. The response ... 
# 2. The response ... 
# </hard rule>
# <principle>
# 1. The response ... 
# 2. The response ... 
# </principle>
# ... (continue until all rules and principles are listed)
# ====================================================================

# <request>
# {query}
# </request>

# <chosen>
# {chosen}
# </chosen>

# <rejected>
# {rejected}
# </rejected>
# """