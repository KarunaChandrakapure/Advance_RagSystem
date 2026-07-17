import re


POLITE_PREFIXES = [
    r"\bcan you tell me(?: about)?\b",
    r"\bcould you tell me(?: about)?\b",
    r"\bplease tell me(?: about)?\b",
    r"\bi would like to know(?: about)?\b",
    r"\bi want to know(?: about)?\b",
    r"\bcan you explain\b",
    r"\bcould you explain\b",
    r"\bplease explain\b",
]

QUESTION_FRAMING_PREFIXES = [
    r"^what should i do if i have\b",
    r"^what should we do if we have\b",
    r"^what to do if i have\b",
    r"^what to do if you have\b",
]

QUESTION_PREFIXES = [
    r"^what is\b",
    r"^what are\b",
    r"^who is\b",
    r"^who are\b",
    r"^where is\b",
    r"^where are\b",
]

DOMAIN_EXPANSIONS = {
    "medical": {
        "symptoms": ["signs", "clinical features"],
        "treatment": ["management", "therapy"],
        "causes": ["etiology", "risk factors"],
        "diagnosis": ["diagnostic criteria", "evaluation"],
    },
    "hr": {
        "leave": ["time off", "absence", "entitlement"],
        "joining": ["onboarding", "appointment", "induction"],
        "resignation": ["notice period", "termination", "separation"],
    },
    "technical": {
        "error": ["failure", "exception", "issue"],
        "install": ["installation", "setup", "configuration"],
        "performance": ["latency", "throughput", "optimization"],
    },
}


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text or "").strip()


def remove_polite_phrasing(query):
    rewritten = query
    for pattern in POLITE_PREFIXES:
        rewritten = re.sub(pattern, "", rewritten, flags=re.IGNORECASE)
    return normalize_whitespace(rewritten)


def remove_question_prefix(query):
    rewritten = query
    for pattern in [*QUESTION_FRAMING_PREFIXES, *QUESTION_PREFIXES]:
        rewritten = re.sub(pattern, "", rewritten, count=1, flags=re.IGNORECASE)
    return normalize_whitespace(rewritten)


def expand_domain_terms(query, domain=None):
    expansions = DOMAIN_EXPANSIONS.get((domain or "").lower(), {})
    if not expansions:
        return query

    original_terms = re.findall(r"\b\w+\b", query.lower())
    additions = []
    for term in original_terms:
        additions.extend(expansions.get(term, []))

    return normalize_whitespace(" ".join([query, *additions]))


def rewrite_query(query, domain=None):
    """Create a retrieval query without changing the original answer query."""
    original = normalize_whitespace(query)
    if not original:
        return ""

    rewritten = remove_polite_phrasing(original.lower())
    rewritten = remove_question_prefix(rewritten)
    rewritten = re.sub(r"[?!.]+$", "", rewritten)
    rewritten = normalize_whitespace(rewritten)
    rewritten = expand_domain_terms(rewritten, domain=domain)
    return rewritten or original
