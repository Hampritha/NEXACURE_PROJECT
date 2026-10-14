
import re
from difflib import SequenceMatcher

from .models import Medicine


def normalize_text(text):
    """Normalize OCR text for conservative medicine-name matching."""
    if not text:
        return ""

    text = str(text).lower()

    # Remove common prescription dosage forms.
    text = re.sub(
        r"\b(?:tab(?:let)?|cap(?:sule)?|inj(?:ection)?|"
        r"syp(?:rup)?)\.?\b",
        " ",
        text,
    )

    # Remove strengths and dosage units, including 40mg and 500 mg.
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?)\b",
        " ",
        text,
    )

    # Normalize punctuation, including hyphens in brand names.
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def get_medicine_details(medicine):
    """Convert a Medicine database object to the existing API format."""
    if not medicine:
        return None

    return {
        "medicine_name": medicine.medicine_name,
        "composition": medicine.composition,
        "uses": medicine.uses,
        "side_effects": medicine.side_effects,
        "image_url": medicine.image_url,
    }


def similarity_score(text1, text2):
    """Calculate similarity between normalized strings."""
    text1 = normalize_text(text1)
    text2 = normalize_text(text2)

    if not text1 or not text2:
        return 0.0

    return SequenceMatcher(None, text1, text2).ratio()


def _contains_sequence(short_tokens, long_tokens):
    """Check whether all short tokens occur consecutively in the long text."""
    if not short_tokens or len(short_tokens) > len(long_tokens):
        return False

    size = len(short_tokens)

    return any(
        long_tokens[index:index + size] == short_tokens
        for index in range(len(long_tokens) - size + 1)
    )


def _match_score(input_text, database_name):
    """
    Return a score only when the medicine name has meaningful support
    in the OCR text. Return zero for unsupported matches.
    """
    input_text = normalize_text(input_text)
    database_name = normalize_text(database_name)

    if not input_text or not database_name:
        return 0.0

    if len(input_text) < 3:
        return 0.0

    if input_text == database_name:
        return 1.0

    input_tokens = input_text.split()
    database_tokens = database_name.split()

    # Multi-word medicine names must occur as a consecutive sequence.
    if len(input_tokens) >= 2 and _contains_sequence(
        input_tokens, database_tokens
    ):
        return 0.97

    if len(database_tokens) >= 2 and _contains_sequence(
        database_tokens, input_tokens
    ):
        return 0.96

    # Support a clearly identifiable brand name on a longer OCR line.
    # Very short tokens such as "MP" are deliberately not sufficient.
    shared_tokens = {
        token
        for token in input_tokens
        if len(token) >= 6 and token in database_tokens
    }

    if shared_tokens:
        return 0.94

    # Allow small OCR spelling errors only for sufficiently long tokens.
    # Do not fuzzy-match entire arbitrary instruction lines.
    if len(input_tokens) <= 3:
        best_token_score = 0.0

        for input_token in input_tokens:
            if len(input_token) < 6:
                continue

            for database_token in database_tokens:
                if len(database_token) < 6:
                    continue

                score = SequenceMatcher(
                    None, input_token, database_token
                ).ratio()

                best_token_score = max(best_token_score, score)

        if best_token_score >= 0.90:
            return best_token_score

    return 0.0


def find_medicine(medicine_name):
    """Find a medicine only when the name has sufficient textual support."""
    if not medicine_name or len(normalize_text(medicine_name)) < 3:
        return None

    medicines = Medicine.objects.all()

    best_match = None
    best_score = 0.0

    for medicine in medicines:
        score = _match_score(
            medicine_name,
            medicine.medicine_name,
        )

        if score > best_score:
            best_score = score
            best_match = medicine

        if score == 1.0:
            return medicine

    # Never force a match just because it is the closest database entry.
    if best_score >= 0.90:
        return best_match

    return None


def find_medicines_from_text(extracted_text):
    """Extract supported medicine matches from OCR text."""
    if not extracted_text:
        return []

    found_medicines = []
    seen_names = set()

    ignored_line_pattern = re.compile(
        r"\b(?:doctor|registration|mbbs|physician|name|age|sex|"
        r"address|phone|date|time|advice|follow|clinic|hospital|md)\b"
        r"|dr\.|reg\.",
        re.IGNORECASE,
    )

    for line in extracted_text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Ignore common headings, not arbitrary substrings.
        if ignored_line_pattern.search(line):
            continue

        # Remove numbering and common prescription prefixes.
        cleaned_line = re.sub(
            r"^\s*\d+\s*[.)\-:]?\s*",
            "",
            line,
        )

        cleaned_line = re.sub(
            r"^\s*(?:tab(?:let)?|cap(?:sule)?|"
            r"inj(?:ection)?|syp(?:rup)?)\.?\s+",
            "",
            cleaned_line,
            flags=re.IGNORECASE,
        )

        cleaned_line = re.sub(
            r"\s+",
            " ",
            cleaned_line,
        ).strip()

        if len(normalize_text(cleaned_line)) < 3:
            continue

        medicine = find_medicine(cleaned_line)

        if not medicine:
            continue

        details = get_medicine_details(medicine)

        if not details:
            continue

        unique_name = details["medicine_name"].strip().lower()

        if unique_name not in seen_names:
            found_medicines.append(details)
            seen_names.add(unique_name)

    return found_medicines
