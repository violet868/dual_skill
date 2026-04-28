def merge_rubric_prompt_v0(rubric_a, rubric_b):
    return f"""You are an expert in designing evaluation rubrics.

Your task is to merge two rubric sets into a smaller unified rubric set.

The goal is to keep the evaluation criteria that are shared or semantically similar between the two rubric sets while removing redundant or overly specific criteria.

### Instructions:
1. Carefully read Rubric Set A and Rubric Set B.
2. Identify rubric items that represent the same or very similar evaluation criteria.
3. Merge similar rubric items into a single clearer rubric.
4. Remove redundant rubric items.
5. Do not introduce completely new evaluation criteria that do not appear in either rubric set.

### Rules:
- Preserve the **same rubric style and structure** as the original rubrics.
- Each rubric must contain a **short rubric name** followed by a **brief explanation**.
- Do not output explanations outside the rubric list.
- Do not add comments or summaries.

### Rubric Set A:
{rubric_a}

### Rubric Set B:
{rubric_b}

### Output format:
1. Rubric name: Explanation
2. Rubric name: Explanation
...
n. Rubric name: Explanation

Please output the merged rubric set:
"""

def merge_rubric_prompt(rubric_a, rubric_b):
    return f"""You are an expert in designing evaluation rubrics.

Your task is to merge two rubric sets into a **smaller and more general rubric set**.

The goal is to keep only the **core evaluation criteria that appear in both rubric sets or represent the same underlying concept**.

### Important Objective
The merged rubric set must be **significantly smaller than the union of the two sets**.  
Prefer **general criteria** over narrow or redundant ones.

### Instructions:
1. Carefully read Rubric Set A and Rubric Set B.
2. Identify rubric items that represent the **same or highly similar evaluation criteria**.
3. Merge those similar items into **one clearer and more general rubric**.
4. Remove redundant, overly specific, or duplicate criteria.
5. If two rubric items evaluate the same concept, **keep only one**.
6. Do **NOT** simply concatenate the two lists.

### Rules:
- The final rubric set must contain **fewer than 30 rubrics**.
- The merged set must be **smaller than both input rubric sets**.
- Do not introduce completely new criteria not present in the inputs.
- Preserve the same format: **Rubric name: Explanation**.
- Do not add comments or summaries.

### Rubric Set A:
{rubric_a}

### Rubric Set B:
{rubric_b}

### Output format:
1. Rubric name: Explanation
2. Rubric name: Explanation
...
n. Rubric name: Explanation
"""