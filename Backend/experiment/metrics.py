# experiment/metrics.py
# Quantitative evaluation metrics for multi-agent discussion quality

import re
import math
from collections import Counter
from typing import List, Dict, Any


def compute_all_metrics(session_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute all evaluation metrics for a single discussion session.

    Parameters
    ----------
    session_data : dict
        Output from DialogueController.run_dialogue()

    Returns
    -------
    dict
        Dictionary of computed metrics
    """
    utterances = session_data["utterances"]
    history = session_data["history"]
    participants = session_data["participants"]

    texts = [u["content"] for u in utterances]
    speakers = [u["speaker"] for u in utterances]

    metrics = {}

    # 1. Basic statistics
    metrics["num_turns"] = len(utterances)
    metrics["num_agents"] = len(participants)
    metrics["avg_word_count"] = _avg_word_count(texts)
    metrics["total_words"] = sum(len(t.split()) for t in texts)

    # 2. Speaker distribution (evenness)
    metrics["speaker_entropy"] = _speaker_entropy(speakers, participants)
    metrics["speaker_balance"] = _speaker_balance(speakers, participants)

    # 3. Lexical diversity
    metrics["type_token_ratio"] = _type_token_ratio(texts)
    metrics["unique_word_ratio"] = _unique_word_ratio(texts)

    # 4. Argument diversity (unique claim approximation)
    metrics["unique_claims"] = _count_unique_claims(texts)
    metrics["claim_density"] = metrics["unique_claims"] / max(1, len(texts))

    # 5. Repetition rate
    metrics["repetition_rate"] = _repetition_rate(texts)
    metrics["self_repetition_rate"] = _self_repetition_rate(utterances)

    # 6. Engagement metrics
    metrics["cross_reference_rate"] = _cross_reference_rate(utterances, participants)
    metrics["question_rate"] = _question_rate(texts)

    # 7. Stance distribution
    metrics["stance_distribution"] = _stance_distribution(utterances)
    metrics["disagreement_rate"] = _disagreement_rate(utterances)

    return metrics


def _avg_word_count(texts: List[str]) -> float:
    if not texts:
        return 0.0
    return sum(len(t.split()) for t in texts) / len(texts)


def _speaker_entropy(speakers: List[str], participants: List[str]) -> float:
    """
    Shannon entropy of speaker distribution.
    Higher = more even distribution. Max = log2(num_agents).
    """
    if not speakers:
        return 0.0
    counts = Counter(speakers)
    total = len(speakers)
    entropy = 0.0
    for name in participants:
        p = counts.get(name, 0) / total
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)


def _speaker_balance(speakers: List[str], participants: List[str]) -> float:
    """
    Normalised speaker balance (0 = one speaker dominates, 1 = perfectly even).
    """
    if not speakers or len(participants) <= 1:
        return 1.0
    counts = Counter(speakers)
    total = len(speakers)
    max_entropy = math.log2(len(participants))
    if max_entropy == 0:
        return 1.0
    entropy = _speaker_entropy(speakers, participants)
    return round(entropy / max_entropy, 4)


def _type_token_ratio(texts: List[str]) -> float:
    """
    Type-token ratio across all utterances.
    Higher = more diverse vocabulary.
    """
    all_words = []
    for text in texts:
        words = re.findall(r'\b\w+\b', text.lower())
        all_words.extend(words)
    if not all_words:
        return 0.0
    return round(len(set(all_words)) / len(all_words), 4)


def _unique_word_ratio(texts: List[str]) -> float:
    """Ratio of words that appear only once."""
    all_words = []
    for text in texts:
        words = re.findall(r'\b\w+\b', text.lower())
        all_words.extend(words)
    if not all_words:
        return 0.0
    counts = Counter(all_words)
    unique = sum(1 for c in counts.values() if c == 1)
    return round(unique / len(counts), 4)


def _count_unique_claims(texts: List[str]) -> int:
    """
    Approximate unique claims by extracting key noun phrases / sentences.
    Uses sentence-level deduplication with Jaccard similarity.
    """
    all_sentences = []
    for text in texts:
        sents = re.split(r'(?<=[.!?])\s+', text.strip())
        all_sentences.extend(s.strip() for s in sents if len(s.strip()) > 10)

    if not all_sentences:
        return 0

    # Deduplicate using Jaccard similarity
    unique = []
    for sent in all_sentences:
        words_a = set(re.findall(r'\b\w+\b', sent.lower()))
        is_duplicate = False
        for existing in unique:
            words_b = set(re.findall(r'\b\w+\b', existing.lower()))
            if not words_a or not words_b:
                continue
            jaccard = len(words_a & words_b) / len(words_a | words_b)
            if jaccard > 0.6:  # Threshold for "same claim"
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append(sent)

    return len(unique)


def _repetition_rate(texts: List[str]) -> float:
    """
    Fraction of sentences that are near-duplicates of earlier ones.
    Lower is better.
    """
    all_sentences = []
    for text in texts:
        sents = re.split(r'(?<=[.!?])\s+', text.strip())
        all_sentences.extend(s.strip() for s in sents if len(s.strip()) > 10)

    if len(all_sentences) <= 1:
        return 0.0

    repeated = 0
    seen = []
    for sent in all_sentences:
        words_a = set(re.findall(r'\b\w+\b', sent.lower()))
        for prev in seen:
            words_b = set(re.findall(r'\b\w+\b', prev.lower()))
            if not words_a or not words_b:
                continue
            jaccard = len(words_a & words_b) / len(words_a | words_b)
            if jaccard > 0.6:
                repeated += 1
                break
        seen.append(sent)

    return round(repeated / len(all_sentences), 4)


def _self_repetition_rate(utterances: List[Dict]) -> float:
    """
    Rate at which each agent repeats their own previous statements.
    """
    if len(utterances) <= 1:
        return 0.0

    agent_history: Dict[str, List[str]] = {}
    self_repeats = 0
    total = 0

    for utt in utterances:
        speaker = utt["speaker"]
        text = utt["content"]
        words_a = set(re.findall(r'\b\w+\b', text.lower()))

        if speaker in agent_history:
            for prev in agent_history[speaker]:
                words_b = set(re.findall(r'\b\w+\b', prev.lower()))
                if not words_a or not words_b:
                    continue
                jaccard = len(words_a & words_b) / len(words_a | words_b)
                if jaccard > 0.5:
                    self_repeats += 1
                    break

        agent_history.setdefault(speaker, []).append(text)
        total += 1

    return round(self_repeats / max(1, total), 4)


def _cross_reference_rate(utterances: List[Dict], participants: List[str]) -> float:
    """
    Rate at which agents reference other agents by name.
    Higher = more engagement between agents.
    """
    if not utterances:
        return 0.0

    references = 0
    for utt in utterances:
        speaker = utt["speaker"]
        text = utt["content"].lower()
        for name in participants:
            if name != speaker and name.lower() in text:
                references += 1
                break  # Count at most one reference per utterance

    return round(references / len(utterances), 4)


def _question_rate(texts: List[str]) -> float:
    """Fraction of utterances containing a question mark."""
    if not texts:
        return 0.0
    questions = sum(1 for t in texts if '?' in t)
    return round(questions / len(texts), 4)


def _stance_distribution(utterances: List[Dict]) -> Dict[str, int]:
    """Count of each stance type across all utterances."""
    dist: Dict[str, int] = {}
    for utt in utterances:
        stance = utt.get("stance", "NEUTRAL")
        dist[stance] = dist.get(stance, 0) + 1
    return dist


def _disagreement_rate(utterances: List[Dict]) -> float:
    """Fraction of utterances with DISAGREE or STRONGLY_DISAGREE stance."""
    if not utterances:
        return 0.0
    disagree = sum(
        1 for utt in utterances
        if utt.get("stance", "") in ("DISAGREE", "STRONGLY_DISAGREE")
    )
    return round(disagree / len(utterances), 4)
