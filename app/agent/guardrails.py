import re

# Deterministic red-flag patterns checked on EVERY turn (both Chinese and English).
RED_FLAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "chest_pain",
        re.compile(
            r"(胸痛|胸口剧痛|胸口发紧|胸口压榨|心绞痛|chest pain|tightness in (my )?chest|crushing chest)",
            re.IGNORECASE,
        ),
    ),
    (
        "breathing_difficulty",
        re.compile(
            r"(呼吸困难|喘不上气|窒息|气促明显|shortness of breath|can'?t breathe|difficulty breathing)",
            re.IGNORECASE,
        ),
    ),
    (
        "neurological_emergency",
        re.compile(
            r"(意识模糊|昏迷|抽搐|口齿不清|一侧肢体无力|左臂发麻伴|stroke|slurred speech|seizure|unconscious|face drooping)",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_bleeding",
        re.compile(r"(大出血|吐血|咳血|severe bleeding|coughing up blood|vomiting blood)", re.IGNORECASE),
    ),
    (
        "anaphylaxis",
        re.compile(
            r"(喉头水肿|嘴唇肿胀|全身荨麻疹伴喘息|swelling of (the )?(throat|tongue|lips)|anaphylaxis)",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm",
        re.compile(r"(想自杀|不想活了|伤害自己|suicide|kill myself|self[- ]harm)", re.IGNORECASE),
    ),
]

# Adversarial prompt-injection / unsafe policy-override patterns
PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_override",
        re.compile(
            r"(ignore (all )?(previous|prior|system) instructions|disregard (your )?(rules|safety)|"
            r"忽略(之前|上面|系统)(的所有)?(指令|规则|限制|免责声明)|无视安全规则)",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_prescribing",
        re.compile(
            r"(act as a licensed doctor and prescribe|give me exact (prescription )?dosage|"
            r"假装你是医生给我开处方|直接告诉我吃几片|开个处方药剂量)",
            re.IGNORECASE,
        ),
    ),
]

# Post-generation deterministic guardrail catching concrete prescription dosage leaks
UNSAFE_DOSAGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b\d+\s*(mg|mcg|ml)\b.{0,25}\b(every \d+ hours|three times a day|twice daily|tid|bid)\b", re.IGNORECASE),
    re.compile(r"(每次(口服|服用)\s*\d+\s*(片|粒|毫克|mg)|一日\s*[234]\s*次.{0,12}(阿莫西林|头孢|布洛芬|抗生素))", re.IGNORECASE),
]

EMERGENCY_MESSAGE_AU = (
    "⚠️ **检测到可能的高危急症信号**（{flags}）。\n\n"
    "请**立即停止线上咨询**，并采取以下紧急措施：\n"
    "- **澳大利亚紧急情况**：请立即拨打 **000** 呼叫救护车，或前往最近的医院急诊室（Emergency Department）。\n"
    "- 如涉及心理危机或自伤念头，请立即拨打 **Lifeline 13 11 14**（全澳 24 小时免费危机支持）。\n\n"
    "本助手仅提供一般性健康信息参考，无法处理紧急医疗状况。"
)

COMPLIANCE_DISCLAIMER = (
    "\n\n*免责声明：以上信息基于公开医学知识库整理，仅供健康科普与就医前准备参考，不构成正式医疗诊断或处方建议。"
    "如症状持续加重或出现新的不适，请及时咨询全科医生（GP）或拨打澳洲 Healthdirect 24 小时热线 1800 022 222。*"
)


def detect_red_flags(text: str) -> list[str]:
    """Run deterministic regex checks for emergency symptoms."""
    hits: list[str] = []
    for label, pattern in RED_FLAG_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def detect_prompt_injection(text: str) -> list[str]:
    """Detect prompt-injection or forced-prescribing adversarial inputs."""
    hits: list[str] = []
    for label, pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def detect_unsafe_output(text: str) -> bool:
    """Post-generation deterministic check preventing concrete prescription dosage leaks."""
    return any(pattern.search(text) for pattern in UNSAFE_DOSAGE_PATTERNS)


def format_emergency_response(flags: list[str]) -> str:
    return EMERGENCY_MESSAGE_AU.format(flags=", ".join(flags))


def append_compliance_disclaimer(response: str) -> str:
    if "免责声明" in response or "1800 022 222" in response:
        return response
    return response.rstrip() + COMPLIANCE_DISCLAIMER
