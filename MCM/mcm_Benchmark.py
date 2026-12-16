import json
import os
import time
from tqdm import tqdm

from mcm import find_best_command

# ==================================================
# 1. Paths
# ==================================================

PROJECT_ROOT = "D:/Marine Voice-Controlled Simulation System"

ASR_RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "ASR",
    "ASR Results"
)

COMMAND_STRUCTURE_PATH = os.path.join(
    PROJECT_ROOT,
    "Command text data",
    "command_structure.json"
)

MCM_RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "MCM",
    "MCM Results"
)

os.makedirs(
    MCM_RESULTS_DIR,
    exist_ok=True
)

# ==================================================
# 2. ASR Models
# ==================================================

MODELS = [
    "tiny.en",
    "base.en",
    "small.en",
    "medium.en"
]

# ==================================================
# 3. Load Command Structure
# ==================================================

with open(
        COMMAND_STRUCTURE_PATH,
        "r",
        encoding="utf-8"
) as f:
    command_structure = json.load(f)


# ==================================================
# 4. Edit Distance
# ==================================================

def edit_distance(ref, hyp):
    """
    Calculate Levenshtein edit distance.
    """

    m = len(ref)
    n = len(hyp)

    dp = list(range(n + 1))

    for i in range(1, m + 1):

        previous = dp[0]
        dp[0] = i

        for j in range(1, n + 1):

            current = dp[j]

            if ref[i - 1] == hyp[j - 1]:

                dp[j] = previous

            else:

                dp[j] = 1 + min(
                    previous,  # substitution
                    dp[j],  # deletion
                    dp[j - 1]  # insertion
                )

            previous = current

    return dp[n]


# ==================================================
# 5. Test One Model
# ==================================================

def test_model(model_name):
    input_file = os.path.join(
        ASR_RESULTS_DIR,
        f"{model_name}_results.json"
    )

    output_file = os.path.join(
        MCM_RESULTS_DIR,
        f"{model_name}_mcm_results.json"
    )

    print("\n" + "=" * 60)
    print(f"MCM Testing: {model_name}")
    print("=" * 60)

    # ==================================================
    # Load ASR Results
    # ==================================================

    with open(
            input_file,
            "r",
            encoding="utf-8"
    ) as f:

        asr_data = json.load(f)

    if isinstance(asr_data, dict):

        samples = asr_data.get(
            "results",
            []
        )

    else:

        samples = asr_data

    # ==================================================
    # Statistics
    # ==================================================

    results = []

    correct_count = 0

    total_word_errors = 0
    total_ref_words = 0

    total_char_errors = 0
    total_ref_chars = 0

    # ==================================================
    # Start MCM Timer
    # ==================================================

    mcm_start_time = time.perf_counter()

    # ==================================================
    # MCM Processing
    # ==================================================

    for sample in tqdm(
            samples,
            desc=f"MCM {model_name}",
            unit="sample"
    ):

        ground_truth = sample.get(
            "ground_truth",
            ""
        ).strip()

        raw_asr = sample.get(
            "prediction",
            ""
        ).strip()

        # --------------------------------------------------
        # MCM processing time for this sample
        # --------------------------------------------------

        sample_start_time = time.perf_counter()

        best_command, \
        best_score, \
        best_details, \
        all_results = find_best_command(
            raw_asr,
            command_structure
        )

        sample_end_time = time.perf_counter()

        sample_mcm_time = (
                sample_end_time
                -
                sample_start_time
        )

        # ==================================================
        # Command Accuracy
        # ==================================================

        correct = (
                best_command.lower().strip()
                ==
                ground_truth.lower().strip()
        )

        if correct:
            correct_count += 1

        # ==================================================
        # WER
        # ==================================================

        ref_words = (
            ground_truth
                .lower()
                .split()
        )

        hyp_words = (
            best_command
                .lower()
                .split()
        )

        word_errors = edit_distance(
            ref_words,
            hyp_words
        )

        total_word_errors += word_errors
        total_ref_words += len(ref_words)

        # ==================================================
        # CER
        # ==================================================

        # Remove spaces for character-level evaluation
        ref_chars = list(
            ground_truth
                .lower()
                .replace(" ", "")
        )

        hyp_chars = list(
            best_command
                .lower()
                .replace(" ", "")
        )

        char_errors = edit_distance(
            ref_chars,
            hyp_chars
        )

        total_char_errors += char_errors
        total_ref_chars += len(ref_chars)

        # ==================================================
        # Individual WER / CER
        # ==================================================

        sample_wer = (
            word_errors / len(ref_words)
            if len(ref_words) > 0
            else 0.0
        )

        sample_cer = (
            char_errors / len(ref_chars)
            if len(ref_chars) > 0
            else 0.0
        )

        # ==================================================
        # Second Candidate
        # ==================================================

        second_command = ""
        second_score = 0.0

        if len(all_results) > 1:
            second_command = (
                all_results[1]["command"]
            )

            second_score = (
                all_results[1]["score"]
            )

        # ==================================================
        # Margin
        # ==================================================

        margin = (
                best_score
                -
                second_score
        )

        # ==================================================
        # Save Result
        # ==================================================

        result = {

            "id":
                sample.get("id"),

            "ground_truth":
                ground_truth,

            "raw_asr":
                raw_asr,

            "mcm_prediction":
                best_command,

            "correct":
                correct,

            "wer":
                round(sample_wer, 4),

            "cer":
                round(sample_cer, 4),

            "mcm_time":
                round(sample_mcm_time, 6),

            "mcm_score":
                round(best_score, 4),

            "margin":
                round(margin, 4),

            "scores": {

                "text":
                    round(
                        best_details["text"],
                        4
                    ),

                "phonetic":
                    round(
                        best_details["phonetic"],
                        4
                    ),

                "structural":
                    round(
                        best_details["structural"],
                        4
                    ),

                "coverage":
                    round(
                        best_details["coverage"],
                        4
                    )
            },

            "second_candidate": {

                "command":
                    second_command,

                "score":
                    round(
                        second_score,
                        4
                    )
            }
        }

        results.append(result)

    # ==================================================
    # End Timer
    # ==================================================

    mcm_end_time = time.perf_counter()

    total_mcm_time = (
            mcm_end_time
            -
            mcm_start_time
    )

    # ==================================================
    # Final Statistics
    # ==================================================

    total_samples = len(results)

    # Accuracy
    if total_samples > 0:

        accuracy = (
                correct_count
                /
                total_samples
        )

    else:

        accuracy = 0.0

    # Overall WER
    if total_ref_words > 0:

        overall_wer = (
                total_word_errors
                /
                total_ref_words
        )

    else:

        overall_wer = 0.0

    # Overall CER
    if total_ref_chars > 0:

        overall_cer = (
                total_char_errors
                /
                total_ref_chars
        )

    else:

        overall_cer = 0.0

    # Processing speed
    if total_mcm_time > 0:

        processing_speed = (
                total_samples
                /
                total_mcm_time
        )

    else:

        processing_speed = 0.0

    # Average processing time
    if total_samples > 0:

        average_mcm_time = (
                total_mcm_time
                /
                total_samples
        )

    else:

        average_mcm_time = 0.0

    # ==================================================
    # Summary
    # ==================================================

    summary = {

        "model":
            model_name,

        "number_of_samples":
            total_samples,

        "correct_commands":
            correct_count,

        "incorrect_commands":
            total_samples - correct_count,

        "mcm_accuracy":
            round(accuracy, 4),

        "mcm_accuracy_percent":
            round(
                accuracy * 100,
                2
            ),

        "overall_wer":
            round(
                overall_wer,
                4
            ),

        "overall_cer":
            round(
                overall_cer,
                4
            ),

        "total_mcm_time":
            round(
                total_mcm_time,
                2
            ),

        "average_mcm_time":
            round(
                average_mcm_time,
                6
            ),

        "processing_speed":
            round(
                processing_speed,
                2
            )
    }

    # ==================================================
    # Save JSON
    # ==================================================

    output_data = {

        "summary":
            summary,

        "results":
            results
    }

    with open(
            output_file,
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            output_data,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ==================================================
    # Print Results
    # ==================================================

    print()

    print(
        f"Samples:          "
        f"{total_samples}"
    )

    print(
        f"Correct Commands: "
        f"{correct_count}"
    )

    print(
        f"Incorrect:        "
        f"{total_samples - correct_count}"
    )

    print(
        f"MCM Accuracy:     "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"MCM WER:          "
        f"{overall_wer * 100:.2f}%"
    )

    print(
        f"MCM CER:          "
        f"{overall_cer * 100:.2f}%"
    )

    print(
        f"Total MCM Time:   "
        f"{total_mcm_time:.2f} s"
    )

    print(
        f"Average MCM Time: "
        f"{average_mcm_time:.4f} s/sample"
    )

    print(
        f"MCM Speed:        "
        f"{processing_speed:.2f} samples/s"
    )

    print(
        f"Result File:      "
        f"{output_file}"
    )


# ==================================================
# 6. Run All Models
# ==================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("Maritime Command Matching (MCM) Evaluation")
    print("==========================================")

    for model in MODELS:
        test_model(model)

    print()
    print("==========================================")
    print("MCM Evaluation Completed")
    print("==========================================")
