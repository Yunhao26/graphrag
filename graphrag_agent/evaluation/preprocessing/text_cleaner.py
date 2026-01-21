import re

def clean_references(answer: str) -> str:
    """
    清理AI回答中的引用数据部分
    
    参数:
        answer: AI生成的回答
        
    返回:
        清理后的回答
    """
    """
    IMPORTANT (FR alignment):
    项目提示词要求引用必须在末尾，并使用法语标题 `### Données citées` + `{'data': ...}`。
    旧实现只匹配中文“引用数据”，会导致法语评测时引用块清理失败，进而污染 EM/F1 等指标。
    """

    if not answer:
        return answer

    cleaned = answer

    # 1) Prefer removing the trailing "Données citées / 引用数据" section entirely.
    #    As per prompts, this section should only appear at the end.
    cleaned = re.sub(
        r"\n*#{1,4}\s*(?:Données citées|Donnees citees|引用数据)\b[\s\S]*\Z",
        "",
        cleaned,
        flags=re.MULTILINE,
    )

    # 2) Fallback: strip a trailing python/JSON-ish dict that contains a top-level `data` key.
    #    This covers cases where the model outputs only `{'data': ...}` without a header.
    if cleaned == answer:
        matches = list(re.finditer(r"\{[\s\r\n\t]*['\"]data['\"]\s*:", cleaned))
        if matches:
            cleaned = cleaned[: matches[-1].start()]

    # Remove trailing whitespace/newlines
    cleaned = cleaned.rstrip()
    return cleaned

def clean_thinking_process(answer: str) -> str:
    """
    清理deep agent回答中的思考过程
    
    参数:
        answer: AI生成的回答
        
    返回:
        清理后的回答，没有思考过程
    """
    # 移除思考过程部分
    cleaned = re.sub(r'<think>[\s\S]*?</think>\s*', '', answer)
    
    # 移除任何多余的空行
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    cleaned = cleaned.strip()
    
    return cleaned