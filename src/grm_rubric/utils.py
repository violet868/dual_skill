from typing import Dict, List
import re
import librosa
import json
from rapidfuzz import fuzz



def clear_think(raw_content: str) -> str:
    assert isinstance(raw_content, str)
    cleaned_content = re.sub(r'<think>.*?</think>', '', raw_content, count= 1, flags=re.DOTALL)
    return cleaned_content

def criteria2str(criteria: list[str]) -> str:
    if criteria is None:
        criteria = []
    assert isinstance(criteria, list)

    candidate_criteria_text = ""
    c = []
    for idx, candidate_criterion in enumerate(criteria, start= 1):
        if isinstance(candidate_criterion, dict):
            c_text = candidate_criterion['content']
        elif isinstance(candidate_criterion, str):
            c_text = candidate_criterion
        c.append(f"<criteria {idx}>{c_text}</criteria {idx}>")
    candidate_criteria_text = "\n".join(c)
    return candidate_criteria_text

def single_criteria2str(criteria) -> str:
    return f"<criteria 1>{criteria['content']}</criteria 1>"

def extract_criteria_from_text(text):

    pattern = r"<criteria\s*(\d+)>(.*?)</criteria\s*\1>"
    matches = re.findall(pattern, text, flags=re.DOTALL)

    criteria_list = []
    for num, content in matches:
        criteria_list.append(content.strip())

    return criteria_list

def extract_criteria_n_from_text(text):

    _criteria_list = text.split("\n")
    criteria_list = []
    for c in _criteria_list:
        if c == "":
            continue
        criteria_list.append(c)

    return criteria_list

def extract_judge_pair(text: str):

    results = {}
    match_a = re.search(r"<Judge A>(.*?)</Judge A>", text, re.DOTALL)
    if match_a:
        block_a = match_a.group(1)
        judge_a_list = extract_criteria_from_text(block_a.strip())
        results["judge_a_list"] = judge_a_list

    match_b = re.search(r"<Judge B>(.*?)</Judge B>", text, re.DOTALL)
    if match_b:
        block_b = match_b.group(1)
        judge_b_list = extract_criteria_from_text(block_b.strip())
        results["judge_b_list"] = judge_b_list
    
    return results

def extract_judge_only(text: str):

    results = {}
    match_a = re.search(r"<Judge A>(.*?)</Judge A>", text, re.DOTALL)
    if match_a:
        block_a = match_a.group(1)
        results["judge_a"] = block_a
    
    match_b = re.search(r"<Judge B>(.*?)</Judge B>", text, re.DOTALL)
    if match_b:
        block_b = match_b.group(1)
        results["judge_b"] = block_b
    
    return results

def extract_omni_answer(response, answer):
    
    assert type(answer) == int
    assert answer in [0, 1, 2]

    pred = None
    pattern = r'\[{1,2}([abcABC])\]{1,2}'
    matches = re.findall(pattern, response)
    if len(matches) > 0:
        pred = matches[-1]
    else:
        pred = None
    if isinstance(pred, str):
        pred = pred.upper()
    
    correct = False
    if pred == 'A' and answer == 0:
        correct = True
    elif pred == 'B' and answer == 1:
        correct = True
    elif pred == 'C' and answer == 2:
        correct = True
    
    return correct, pred

def extract_predict(response):
    
    pred = None
    pattern = r'\[{1,2}([abcABC])\]{1,2}'
    matches = re.findall(pattern, response)
    if len(matches) > 0:
        pred = matches[-1]
    else:
        pred = None
    
    if isinstance(pred, str):
        pred = pred.upper()
    
    if pred is None:
        try:
            pattern = re.compile(r"<think>[\s\S]*?</think>")
            json_response = pattern.sub("", response).replace("<think>", "").replace("</think>", "").strip()
            response = json.loads(json_response)
            pred = response['winner']
            assert pred == 'A' or pred == 'B'
        except:
            pred = None
    return pred

def extract_codejudgebench_predict(response):
    
    pred = None
    RESPONSE_PATTERNS_A = ["[[A>B]]", "boxed{A>B}"]
    RESPONSE_PATTERNS_B = ["[[B>A]]", "boxed{B>A}"]

    if "</think>" in response:
        response = response.split("</think>")[1]
    

    pred_a = max([response.rfind(pattern) for pattern in RESPONSE_PATTERNS_A])
    pred_b = max([response.rfind(pattern) for pattern in RESPONSE_PATTERNS_B])
    
    if pred_a > pred_b:
        pred = "A"
    elif pred_a < pred_b:
        pred = "B"

    return pred

def split_into_three_parts(text: str):

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    criteria_match = re.search(
        r"<Rubric-Judge>(.*?)(?=<Judge A>)",
        text,
        flags=re.DOTALL
    )
    judge_a_match = re.search(
        r"<Judge A>(.*?)(?=</Judge A>)",
        text,
        flags=re.DOTALL
    )
    judge_b_match = re.search(
        r"<Judge B>(.*?)(?=</Judge B>)",
        text,
        flags=re.DOTALL
    )
    criteria = criteria_match.group(1).strip() if criteria_match else ""
    judge_a = judge_a_match.group(1).strip() if judge_a_match else ""
    judge_b = judge_b_match.group(1).strip() if judge_b_match else ""

    return criteria, judge_a, judge_b

def parse_rubric_judge_output(output: str, single: bool=False) -> Dict:
    
    results = {"rubric_judge": [], "verdict": None}
    try:
        if single:
            criteria_matches = re.findall(r"<Rubric-Judge>(.*?)\Z", output, re.S)
        else:
            criteria_matches = re.findall(r"<Rubric-Judge\s*\d+>(.*?)</Rubric-Judge\s*\d+>", output, re.S)
        ç
        for crit in criteria_matches:
            crit_before_A = crit.split("<Judge A>")[0].strip()
            # 提取 Judge A
            judge_A_match = re.search(r"<Judge A>(.*?)</Judge A>", crit, re.S)
            judge_A = judge_A_match.group(1).strip() if judge_A_match else None

            # 提取 Judge B
            judge_B_match = re.search(r"<Judge B>(.*?)</Judge B>", crit, re.S)
            judge_B = judge_B_match.group(1).strip() if judge_B_match else None
            
            criterion_dict={
                "criterion": crit_before_A,
                "judge_A": judge_A,
                "judge_B": judge_B,
            }

            if criterion_dict["criterion"] is None or criterion_dict['judge_A'] is None or criterion_dict['judge_B'] is None:
                raise Exception(f"Parse Criterion failed. Text:[{crit}]. will skip it.")
            
            results["rubric_judge"].append(criterion_dict)
        assert len(results["rubric_judge"]) > 0
    except Exception as e:
        criteria, judge_a, judge_b = split_into_three_parts(output)
        results["rubric_judge"].append({
            "criterion": criteria,
            "judge_A": judge_a,
            "judge_B": judge_b,
        })

    pred = None
    pattern = r'\[{1,2}([abcABC])\]{1,2}'
    matches = re.findall(pattern, output)
    if len(matches) > 0:
        pred = matches[-1]
    else:
        match = re.search(r"<Final Verdict>(.*?)</Final Verdict>", output)
        pred = match.group(1) if match else None
    
    if isinstance(pred, str):
        pred = pred.upper()
    results["verdict"] = pred

    return results

### no split
def extract_rubric(output: str):
    return output

def extract_openrubric_predict(output: str):
    pred = None
    text_lower = output.lower()
    m = re.search(r"winner\s*:\s*(?:response\s*)?([ab])", text_lower)
    if m:
        pred = m.group(1).upper()
    return pred


# def split_into_three_parts(text: str):

#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
#     criteria_match = re.search(
#         r"<Criteria>(.*?)(?=<Judge A>)",
#         text,
#         flags=re.DOTALL
#     )
#     judge_a_match = re.search(
#         r"<Judge A>(.*?)(?=</Judge A>)",
#         text,
#         flags=re.DOTALL
#     )
#     judge_b_match = re.search(
#         r"<Judge B>(.*?)",
#         text,
#         flags=re.DOTALL
#     )
#     criteria = criteria_match.group(1).strip() if criteria_match else ""
#     judge_a = judge_a_match.group(1).strip() if judge_a_match else ""
#     judge_b = judge_b_match.group(1).strip() if judge_b_match else ""

#     return criteria, judge_a, judge_b

# def parse_rubric_judge_output(output: str, single: bool=False) -> Dict:
    
#     results = {"rubric_judge": [], "verdict": None}
#     try:
#         if single:
#             criteria_matches = re.findall(r"<Criteria>(.*?)</Criteria>", output, re.S)
#         else:
#             criteria_matches = re.findall(r"<Criteria\s*\d+>(.*?)</Criteria\s*\d+>", output, re.S)
        
#         for crit in criteria_matches:
#             crit_before_A = crit.split("<Judge A>")[0].strip()
#             # 提取 Judge A
#             judge_A_match = re.search(r"<Judge A>(.*?)</Judge A>", crit, re.S)
#             judge_A = judge_A_match.group(1).strip() if judge_A_match else None

#             # 提取 Judge B
#             judge_B_match = re.search(r"<Judge B>(.*?)</Judge B>", crit, re.S)
#             judge_B = judge_B_match.group(1).strip() if judge_B_match else None
            
#             criterion_dict={
#                 "criterion": crit_before_A,
#                 "judge_A": judge_A,
#                 "judge_B": judge_B,
#             }

#             if criterion_dict["criterion"] is None or criterion_dict['judge_A'] is None or criterion_dict['judge_B'] is None:
#                 raise Exception(f"Parse Criterion failed. Text:[{crit}]. will skip it.")
            
#             results["rubric_judge"].append(criterion_dict)
#         assert len(results["rubric_judge"]) > 0
#     except Exception as e:
#         criteria, judge_a, judge_b = split_into_three_parts(output)
#         results["rubric_judge"].append({
#             "criterion": criteria,
#             "judge_A": judge_a,
#             "judge_B": judge_b,
#         })

#     pred = None
#     pattern = r'\[{1,2}([abcABC])\]{1,2}'
#     matches = re.findall(pattern, output)
#     if len(matches) > 0:
#         pred = matches[-1]
#     else:
#         match = re.search(r"<Final Verdict>(.*?)</Final Verdict>", output)
#         pred = match.group(1) if match else None
    
#     if isinstance(pred, str):
#         pred = pred.upper()
#     results["verdict"] = pred

#     return results

def is_longer_than_100s(path: str) -> bool:

    duration = librosa.get_duration(path=path)
    return duration > 100


def extract_query(output:str):

    # 提取所有 query
    queries = re.findall(r"<query>(.*?)</query>", output, re.DOTALL)
    queries = [q.strip() for q in queries]

    return queries


def is_similar(a, b, threshold=80):
    return fuzz.token_sort_ratio(a, b) >= threshold



def extract_rubric_short(rubric_text):
    """
    提取 **xxx** 中的内容
    """
    match = re.search(r"\*\*(.*?)\*\*", rubric_text)
    if match:
        return match.group(1).strip()
    return rubric_text.split(":")[0].strip()

def comparison(pred, answer):
    
    correct = False
    if pred == 'A' and answer == 0:
        correct = True
    elif pred == 'B' and answer == 1:
        correct = True
    elif pred == 'C' and answer == 2:
        correct = True
    
    return correct, pred

def extract_skills(text):
    """
    从模型输出中抽取 <skill>...</skill> 块
    返回: List[str]
    """

    if not text or not isinstance(text, str):
        return []

    # 提取所有 <skill>...</skill>
    pattern = r"<skill>(.*?)</skill>"
    matches = re.findall(pattern, text, re.S)

    # 清理 + 过滤空内容
    skills = []
    for m in matches:
        m = m.strip()
        if m:
            skills.append(m)

    return skills

def extract_decision(text: str) -> bool:
    match = re.search(r"<decision>\s*(.*?)\s*</decision>", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return False

    content = match.group(1).strip().upper()

    if content == "MERGE":
        return True
    return False