"""Text heuristics shared by endpointing and speculation: normalisation, completeness, corrections and negations.

Shruti outputs lowercase text without punctuation (English in Latin script, Hindi in Devanagari), so these rules work
on words, not punctuation.
"""
from __future__ import annotations

import re
import unicodedata

FILLERS = {"um", "uh", "uhm", "umm", "hmm", "hm", "mm", "er", "erm", "ah", "eh", "aa", "अ", "उम", "हम्म"}

# A transcript ending in one of these is almost certainly unfinished.
INCOMPLETE_TAIL = {
    # English function words
    "and", "or", "but", "so", "because", "cause", "if", "when", "while", "although", "though", "unless", "until",
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "of", "to", "in", "on", "at", "for", "with", "from", "by", "about", "into", "onto", "than", "as", "like",
    "is", "are", "was", "were", "be", "been", "am", "do", "does", "did", "can", "could", "will", "would",
    "should", "shall", "may", "might", "must", "have", "has", "had", "what", "which", "who", "whom", "whose",
    "where", "how", "why", "whether", "some", "any", "very", "more", "most", "also", "then", "not", "don't", "dont",
    "i", "we", "it's", "let's", "i'm", "please", "maybe", "between", "after", "before", "over", "under",
    "through", "via", "per", "versus", "vs",
    # Hindi / Hinglish connectives, postpositions and auxiliaries that need a continuation
    "और", "या", "लेकिन", "पर", "मगर", "कि", "तो", "का", "की", "के", "को", "में", "से", "ने", "पे", "क्योंकि",
    "अगर", "जब", "जो", "aur", "ya", "lekin", "ki", "ka", "ke", "ko", "mein", "se", "ne", "agar", "jab", "kyunki",
}

# Nouns that usually take a complement ("what is the capital ... of France"); ending on one is ambiguous.
RELATIONAL_TAIL = {
    "capital", "population", "name", "meaning", "price", "cost", "size", "height", "weight", "distance",
    "difference", "opposite", "value", "number", "author", "president", "prime", "temperature", "weather",
    "time", "definition", "square", "root", "sum", "half", "percent", "rest", "part", "kind", "type", "best",
}

# English questions often end on a stranded preposition whose object is the wh-word ("what is python used for",
# "where are you from"). That is a finished question when the preposition follows a verb or predicate adjective;
# after a noun or determiner ("what is the capital of", "tell me about the") it is still unfinished.
WH_START = {"what", "who", "whom", "where", "which", "how", "why", "when", "what's", "who's", "where's"}
STRANDED_PREP = {"for", "to", "about", "from", "with", "in", "on", "at", "of", "like", "by", "into", "after", "over"}
STRANDING_HEAD = {
    "come", "comes", "came", "go", "goes", "went", "talk", "talking", "talked", "look", "looking", "looked",
    "use", "used", "made", "make", "live", "lives", "living", "belong", "belongs", "listen", "listening", "work",
    "works", "working", "think", "thinking", "wait", "waiting", "pay", "paying", "paid", "ask", "asking", "asked",
    "apply", "depend", "depends", "refer", "referring", "deal", "care", "worry", "worried", "afraid", "interested",
    "good", "known", "famous", "used", "named", "called", "born", "based", "from", "mean", "meant", "point",
    "pointing", "aim", "aiming", "searching", "search", "searched", "playing", "play", "afraid", "scared",
    "responsible", "similar", "different", "compared", "related", "connected", "made", "built", "written",
    "for", "up", "out", "back",
}
# "to do that", "i like this": a demonstrative used as a pronoun after these verbs ends the sentence.
PRONOUN_DEMONSTRATIVE_HEAD = {"do", "does", "did", "doing", "done", "like", "love", "hate", "want", "need", "try",
                               "explain", "repeat", "say", "said", "mean", "fix", "change", "stop"}

CORRECTION_CUES = (
    "actually", "i mean", "no wait", "wait", "sorry", "scratch that", "never mind", "nevermind", "rather",
    "instead", "correction", "not that", "hold on", "nahi nahi", "नहीं नहीं", "मतलब", "रुको",
)
NEGATIONS = {"don't", "dont", "do", "not", "no", "never", "cancel", "stop", "नहीं", "मत", "mat", "nahi", "na"}


def _keep(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN" or ch in "' "


def normalize(text: str) -> str:
    """Lowercase, unify apostrophes, drop punctuation (keeping Devanagari vowel signs), collapse whitespace."""
    t = unicodedata.normalize("NFC", text or "").lower().replace("’", "'").replace("`", "'")
    t = "".join(ch if _keep(ch) else " " for ch in t)
    t = re.sub(r"\b(\w+) ' (\w+)\b", r"\1'\2", t)
    t = re.sub(r"\s+", " ", t).strip()
    # "don t" (Shruti) == "don't" (typed): join a split contraction
    t = re.sub(r"\b(don|can|won|isn|aren|wasn|weren|doesn|didn|couldn|wouldn|shouldn|haven|hasn|it|i|you|we|they|that|what|let) (t|s|m|re|ve|ll|d)\b",
               r"\1'\2", t)
    return t


def normalize_words(text: str) -> list[str]:
    return [w for w in normalize(text).split() if w not in FILLERS]


def same_request(a: str, b: str) -> bool:
    """True when two transcripts are the same request (ignoring case, punctuation and filler words)."""
    return normalize_words(a) == normalize_words(b)


def has_correction(text: str) -> bool:
    n = " " + normalize(text) + " "
    return any(f" {c} " in n for c in CORRECTION_CUES)


def completeness(text: str) -> str:
    """'empty', 'incomplete', 'uncertain' or 'complete' - a conservative judgement used for endpoint timing and
    speculation. It never decides the final transcript; it only decides how long to wait and whether to think ahead."""
    words = normalize_words(text)
    if not words:
        return "empty"
    last = words[-1]
    if last in INCOMPLETE_TAIL and not _finished_despite_tail(words):
        return "incomplete"
    # a correction cue at the very end ("open the door actually") means more is coming
    n = normalize(text)
    if any(n.endswith(" " + c) or n == c for c in CORRECTION_CUES):
        return "incomplete"
    if last in RELATIONAL_TAIL and len(words) >= 3:
        return "uncertain"
    # A lone word is usually the start of something longer ("hello, ...", "so ..."); only short answers that
    # stand on their own get the fast endpoint. Greetings wait a little longer because a request usually follows.
    if len(words) == 1 and last not in {"thanks", "yes", "no", "okay", "ok", "stop", "bye", "goodbye", "nice",
                                        "great", "cool", "sure", "हाँ", "हां", "नहीं", "धन्यवाद", "शुक्रिया"}:
        return "uncertain"
    return "complete"


def _finished_despite_tail(words: list[str]) -> bool:
    """Narrow exceptions to INCOMPLETE_TAIL: stranded prepositions in wh-questions and demonstrative pronouns."""
    if len(words) < 3:
        return False
    last, prev = words[-1], words[-2]
    if last in STRANDED_PREP and words[0] in WH_START and (
            prev in STRANDING_HEAD or prev in {"you", "it", "this", "that", "he", "she", "they", "we", "i", "them"}):
        return True                     # "what is python used for", "where are you from", "what is it like"
    if last in {"that", "this"} and prev in PRONOUN_DEMONSTRATIVE_HEAD:
        return True
    return False


def speculation_allowed(text: str, mid_speech: bool) -> bool:
    """Conservative gate for starting a speculative generation."""
    if completeness(text) != "complete":
        return False
    if mid_speech and has_correction(text):
        return False       # the user is revising themselves; wait for the final transcript
    if mid_speech and len(normalize_words(text)) < 3:
        return False
    return True
