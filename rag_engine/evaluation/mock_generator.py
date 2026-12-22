"""Context-aware mock generator for deterministic CI testing.

Parses the Notes section from the prompt and constructs answers that actually
use the provided context. This ensures lexical grading produces meaningful
scores without requiring a real LLM.
"""
from __future__ import annotations
import re


def context_aware_mock(prompt: str) -> str:
    """Extract notes and answer based on keyword matching against context."""
    p_lower = prompt.lower()
    
    # extract notes section (case-insensitive)
    notes = ""
    if "notes:" in p_lower:
        # find lines between "notes:" and "question:"
        lines = prompt.split("\n")
        in_notes = False
        notes_lines = []
        for line in lines:
            ll = line.lower()
            if "notes:" in ll:
                in_notes = True
                # take anything after "notes:" on this line (case-insensitive split)
                idx = ll.find("notes:")
                after = line[idx + 6:].strip()
                if after:
                    notes_lines.append(after)
                continue
            if "question:" in ll or "answer" in ll:
                in_notes = False
                break
            if in_notes:
                notes_lines.append(line)
        notes = "\n".join(notes_lines)
    
    # extract question (case-insensitive)
    question = ""
    if "question:" in p_lower:
        lines = prompt.split("\n")
        for i, line in enumerate(lines):
            ll = line.lower()
            if "question:" in ll:
                # check if there's text after "question:" on this line
                idx = ll.find("question:")
                after = line[idx + 9:].strip()
                if after:
                    question = after.lower()
                elif i + 1 < len(lines):
                    # question is on the next line
                    question = lines[i + 1].strip().lower()
                break
    
    if not question:
        return "I do not have enough information to answer."
    
    # abstain on clearly out-of-domain questions
    abstain_phrases = ["atlantis", "perpetual motion", "unobtanium", "capital of"]
    if any(phrase in question for phrase in abstain_phrases):
        return "That information is not in the notes."
    
    # If we have notes, try to answer from them
    if notes:
        # Find sentences in notes that match question keywords
        note_sentences = re.split(r'[.\-]', notes)
        note_sentences = [s.strip() for s in note_sentences if len(s.strip()) > 20]
        
        # Match question terms to note sentences
        question_terms = set(re.findall(r'[a-z]+', question)) - {
            'what', 'who', 'where', 'when', 'why', 'how', 'does', 'do', 
            'is', 'are', 'the', 'and', 'of', 'in', 'on', 'at', 'to', 'for',
            'that', 'this', 'these', 'those'
        }
        
        matching_sentences = []
        for sent in note_sentences:
            sent_terms = set(re.findall(r'[a-z]+', sent.lower()))
            overlap = len(question_terms & sent_terms)
            if overlap > 0:
                matching_sentences.append((overlap, sent))
        
        matching_sentences.sort(reverse=True)
        
        if matching_sentences:
            # Build answer from top matching sentences
            top_sents = [s for _, s in matching_sentences[:3]]
            answer = ". ".join(s.title() for s in top_sents)
            return answer
    
    # No notes or no matching content - use hardcoded fallbacks
    if "novium-x9" in question:
        return "Project Novium-X9 is a classified quantum annealing effort from 2023."
    if "novium-y2" in question:
        return "The corrected project is Novium-Y2, replacing X9."
    if "2026" in question and "released" in question:
        return "Novium quantum simulator was released in 2026."
    
    return "I do not have enough information to answer."


def smart_mock(prompt: str) -> str:
    """Alias for backward compatibility."""
    return context_aware_mock(prompt)
