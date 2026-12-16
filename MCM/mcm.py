from difflib import SequenceMatcher
from metaphone import doublemetaphone
import json
import re


def extract_value(input_text):
    """
    Extract numeric VALUE from original ASR output.

    Examples:
        "Port 15" -> 15
        "Port steer 175" -> 175
        "Starboard steer 82" -> 82

    Returns:
        int or None
    """

    numbers = re.findall(r'\d+', input_text)

    if not numbers:
        return None

    return int(numbers[-1])


# ==================================================
# 1. Load Command Data
# ==================================================

def load_json_files():
    with open(
            "D:/Marine Voice-Controlled Simulation System/Command text data/slot_dictionary.json",
            "r",
            encoding="utf-8"
    ) as f:
        slot_dictionary = json.load(f)

    with open(
            "D:/Marine Voice-Controlled Simulation System/Command text data/command_structure.json",
            "r",
            encoding="utf-8"
    ) as f:
        command_structure = json.load(f)

    return slot_dictionary, command_structure


# ==================================================
# 2. Text Similarity
# ==================================================

def text_similarity(input_text, command_text):
    """
    Calculate text similarity between ASR input
    and a standard maritime command.

    Returns:
        float: similarity score between 0.0 and 1.0
    """

    input_text = input_text.lower().strip()
    command_text = command_text.lower().strip()

    score = SequenceMatcher(
        None,
        input_text,
        command_text
    ).ratio()

    return score


# ==================================================
# 3. Phonetic Similarity
# ==================================================

def phonetic_similarity(input_text, command_text):
    """
    Calculate phonetic similarity between ASR input
    and a standard maritime command.

    Returns:
        float: phonetic similarity score between 0.0 and 1.0
    """

    input_text = input_text.lower().strip()
    command_text = command_text.lower().strip()

    # Convert text to phonetic codes
    input_phonetic = doublemetaphone(
        input_text
    )[0]

    command_phonetic = doublemetaphone(
        command_text
    )[0]

    score = SequenceMatcher(
        None,
        input_phonetic,
        command_phonetic
    ).ratio()

    return score


# ==================================================
# 4. Slot Matching
# ==================================================

def slot_match(
        input_text,
        slot_value,
        threshold=0.60
):
    """
    Check whether a slot value is supported
    by the ASR input.

    Returns:
        matched
        best_score
        best_segment
    """

    input_text = input_text.lower().strip()
    slot_value = str(slot_value).lower().strip()

    input_words = input_text.split()
    slot_words = slot_value.split()

    best_score = 0.0
    best_segment = ""

    # Allow segment length +/- 1
    min_length = max(
        1,
        len(slot_words) - 1
    )

    max_length = (
            len(slot_words) + 1
    )

    for length in range(
            min_length,
            max_length + 1
    ):

        for i in range(
                len(input_words) - length + 1
        ):

            segment = " ".join(
                input_words[
                i:i + length
                ]
            )

            # Text similarity
            text_score = text_similarity(
                segment,
                slot_value
            )

            # Phonetic similarity
            phonetic_score = phonetic_similarity(
                segment,
                slot_value
            )

            # Combined word score
            word_score = (
                    0.5 * text_score
                    +
                    0.5 * phonetic_score
            )

            if word_score > best_score:
                best_score = word_score
                best_segment = segment

    matched = (
            best_score >= threshold
    )

    return (
        matched,
        best_score,
        best_segment
    )


# ==================================================
# 5. Structural Score
# ==================================================

def structural_score(
        input_text,
        command_text,
        command_structure,
        threshold=0.60
):
    """
    Calculate structural similarity.

    Structural Score =
        matched required slots
        /
        total required slots
    """

    required_slots = command_structure.get(
        command_text
    )

    if required_slots is None:
        return 0.0, {}

    total_slots = len(
        required_slots
    )

    if total_slots == 0:
        return 0.0, {}

    matched_slots = 0

    details = {}

    # Check every required slot
    for slot_name, slot_value in required_slots.items():

        matched, word_score, best_segment = slot_match(
            input_text,
            slot_value,
            threshold
        )

        if matched:
            matched_slots += 1

        details[slot_name] = {

            "value": slot_value,

            "segment": best_segment,

            "word_score": word_score,

            "matched": matched
        }

    # Structural Score
    score = (
            matched_slots
            /
            total_slots
    )

    return score, details


# ==================================================
# 6. Coverage Score
# ==================================================

def coverage_score(
        input_text,
        command_text,
        command_structure,
        threshold=0.60
):
    """
    Calculate how much of the ASR input
    is explained by the candidate command.

    Coverage Score =
        explained input tokens
        /
        total input tokens
    """

    input_text = (
        input_text
            .lower()
            .strip()
    )

    required_slots = command_structure.get(
        command_text
    )

    if required_slots is None:
        return 0.0, {}

    input_words = input_text.split()

    if len(input_words) == 0:
        return 0.0, {}

    # Record explained tokens
    explained_tokens = [
                           False
                       ] * len(input_words)

    details = {}

    # Check every required slot
    for slot_name, slot_value in required_slots.items():

        slot_value = str(
            slot_value
        ).lower()

        best_score = 0.0

        best_start = None
        best_end = None

        best_segment = ""

        slot_words = (
            slot_value.split()
        )

        # Allow segment length +/- 1
        min_length = max(
            1,
            len(slot_words) - 1
        )

        max_length = (
                len(slot_words) + 1
        )

        for length in range(
                min_length,
                max_length + 1
        ):

            for start in range(
                    len(input_words) - length + 1
            ):

                end = (
                        start + length
                )

                segment = " ".join(
                    input_words[
                    start:end
                    ]
                )

                # Text similarity
                text_score = text_similarity(
                    segment,
                    slot_value
                )

                # Phonetic similarity
                phonetic_score = phonetic_similarity(
                    segment,
                    slot_value
                )

                # Combined score
                word_score = (
                        0.5 * text_score
                        +
                        0.5 * phonetic_score
                )

                if word_score > best_score:
                    best_score = word_score

                    best_start = start
                    best_end = end

                    best_segment = segment

        matched = (
                best_score >= threshold
        )

        # Mark explained tokens
        if matched:

            for i in range(
                    best_start,
                    best_end
            ):
                explained_tokens[i] = True

        details[slot_name] = {

            "value": slot_value,

            "segment": best_segment,

            "word_score": best_score,

            "matched": matched
        }

    explained_count = sum(
        explained_tokens
    )

    score = (
            explained_count
            /
            len(input_words)
    )

    return score, details


# ==================================================
# 7. MCM Score
# ==================================================

def mcm_score(
        input_text,
        command_text,
        command_structure
):
    """
    Calculate the final MCM score.

    MCM = Maritime Command Matching

    MCM Score =
          0.25 * Text Similarity
        + 0.25 * Phonetic Similarity
        + 0.25 * Structural Score
        + 0.25 * Coverage Score

    Returns:
        final_score
        details
    """

    # ----------------------------------------------
    # 1. Text Similarity
    # ----------------------------------------------

    text_score = text_similarity(
        input_text,
        command_text
    )

    # ----------------------------------------------
    # 2. Phonetic Similarity
    # ----------------------------------------------

    phonetic_score = phonetic_similarity(
        input_text,
        command_text
    )

    # ----------------------------------------------
    # 3. Structural Score
    # ----------------------------------------------

    structural, structural_details = structural_score(
        input_text,
        command_text,
        command_structure
    )

    # ----------------------------------------------
    # 4. Coverage Score
    # ----------------------------------------------

    coverage, coverage_details = coverage_score(
        input_text,
        command_text,
        command_structure
    )

    # ----------------------------------------------
    # 5. Final MCM Score
    # ----------------------------------------------

    final_score = (
            0.25 * text_score
            +
            0.25 * phonetic_score
            +
            0.25 * structural
            +
            0.25 * coverage
    )

    details = {

        "text": text_score,

        "phonetic": phonetic_score,

        "structural": structural,

        "coverage": coverage,

        "final": final_score,

        "structural_details":
            structural_details,

        "coverage_details":
            coverage_details
    }

    return (
        final_score,
        details
    )


def restore_value(
        best_command,
        original_value,
        command_structure
):
    """
    Restore the VALUE extracted from the original ASR
    into the matched maritime command.
    """

    # ASR did not contain a numeric VALUE
    if original_value is None:
        return best_command

    command_slots = command_structure.get(
        best_command,
        {}
    )

    # Matched command does not require VALUE
    if "VALUE" not in command_slots:
        return best_command

    standard_value = command_slots["VALUE"]

    # Replace the original command VALUE
    restored_command = re.sub(
        rf'\b{re.escape(str(standard_value))}\b',
        str(original_value),
        best_command
    )

    return restored_command


# ==================================================
# 8. Find Best Maritime Command
# ==================================================

def find_best_command(
        input_text,
        command_structure
):
    """
    Find the best matching standard maritime command
    for the ASR input using MCM.

    Process:
        1. Extract VALUE from original ASR input
        2. Run normal MCM matching
        3. Find the best command
        4. Restore original VALUE

    Returns:
        final_command
        best_score
        best_details
        all_results
    """

    # ==================================================
    # 1. Extract VALUE from original ASR
    # ==================================================

    original_value = extract_value(
        input_text
    )

    # ==================================================
    # 2. Normal MCM Matching
    # ==================================================

    all_results = []

    # Compare ASR input with every standard command
    for command_text in command_structure.keys():
        score, details = mcm_score(
            input_text,
            command_text,
            command_structure
        )

        all_results.append({
            "command": command_text,
            "score": score,
            "details": details
        })

    # ==================================================
    # 3. Sort from highest score to lowest score
    # ==================================================

    all_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # Best candidate
    best_result = all_results[0]

    best_command = (
        best_result["command"]
    )

    best_score = (
        best_result["score"]
    )

    best_details = (
        best_result["details"]
    )

    # ==================================================
    # 4. Restore VALUE from original ASR
    # ==================================================

    final_command = restore_value(
        best_command,
        original_value,
        command_structure
    )

    # ==================================================
    # 5. Return
    # ==================================================

    return (
        final_command,
        best_score,
        best_details,
        all_results
    )
