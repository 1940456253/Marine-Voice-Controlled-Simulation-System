"""
ASR Dataset Generation

数据集配置：
42 条标准海事操纵指令
× 10 个英语 TTS Voice
× 5 种语速 Rate
× 5 种音调 Pitch
× 1 种固定音量 Volume

总数据量：
42 × 10 × 5 × 5 = 10,500 条语音

变量：
- Voice：10种不同地区、男女英语音色
- Rate：-30%, -15%, 0%, +15%, +30%
- Pitch：-20Hz, -10Hz, 0Hz, +10Hz, +20Hz
- Volume：固定为 0%

TTS生成：
- 使用 Edge-TTS
- 最大并发请求数：50
- 已存在的音频自动跳过
- 失败任务自动重试
"""

import os
import json
import asyncio
import edge_tts
from tqdm import tqdm

# ==================================================
# 1. 路径
# ==================================================

COMMAND_FILE = "../Command text data/command_structure.json"

DATASET_DIR = "../ASR/ASR Dataset"
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
DATASET_FILE = os.path.join(DATASET_DIR, "asr_dataset.json")

# ==================================================
# 2. TTS Parameters
# ==================================================

VOICES = [
    # US
    "en-US-GuyNeural",
    "en-US-JennyNeural",

    # UK
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",

    # Australia
    "en-AU-WilliamNeural",
    "en-AU-NatashaNeural",

    # India
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",

    # Canada
    "en-CA-LiamNeural",
    "en-CA-ClaraNeural"
]

RATES = [
    "-30%",
    "-15%",
    "+0%",
    "+15%",
    "+30%"
]

PITCHES = [
    "-20Hz",
    "-10Hz",
    "+0Hz",
    "+10Hz",
    "+20Hz"
]

VOLUME = "+0%"

# ==================================================
# 3. Generation Settings
# ==================================================

# 最大并发请求数量
MAX_CONCURRENT = 50

# 最大重试次数
MAX_RETRIES = 3

# 每次重试前等待时间
RETRY_DELAY = 1


# ==================================================
# 4. TTS
# ==================================================

async def text_to_speech(
        text,
        voice,
        rate,
        pitch,
        output_file,
        semaphore
):
    async with semaphore:
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=VOLUME
        )

        await communicate.save(output_file)


# ==================================================
# 5. Generate Single Sample
# ==================================================

async def generate_sample(
        sample,
        semaphore,
        progress_bar
):
    output_file = sample["audio_system_path"]

    # ----------------------------------------------
    # 已存在 → 直接跳过
    # ----------------------------------------------

    if os.path.exists(output_file):
        sample["success"] = True
        sample["skipped"] = True

        progress_bar.update(1)

        return sample

    # ----------------------------------------------
    # 不存在 → 生成 + 自动重试
    # ----------------------------------------------

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            await text_to_speech(
                sample["ground_truth"],
                sample["voice"],
                sample["rate"],
                sample["pitch"],
                output_file,
                semaphore
            )

            sample["success"] = True
            sample["skipped"] = False

            progress_bar.update(1)

            return sample

        except Exception as e:

            last_error = str(e)

            # 删除可能生成的不完整文件
            if os.path.exists(output_file):
                try:
                    os.remove(output_file)
                except OSError:
                    pass

            if attempt < MAX_RETRIES:
                await asyncio.sleep(
                    RETRY_DELAY * attempt
                )

    # ----------------------------------------------
    # 三次全部失败
    # ----------------------------------------------

    sample["success"] = False
    sample["skipped"] = False
    sample["error"] = last_error

    progress_bar.update(1)

    return sample


# ==================================================
# 6. Main
# ==================================================

async def main():
    # ----------------------------------------------
    # Load Standard Commands
    # ----------------------------------------------

    with open(COMMAND_FILE, "r", encoding="utf-8") as f:
        command_structure = json.load(f)

    commands = list(command_structure.keys())

    total_samples = (
            len(commands)
            * len(VOICES)
            * len(RATES)
            * len(PITCHES)
    )

    print("Number of commands:", len(commands))
    print("Number of voices:", len(VOICES))
    print("Number of rates:", len(RATES))
    print("Number of pitches:", len(PITCHES))

    print(
        "Maximum concurrent requests:",
        MAX_CONCURRENT
    )

    print(
        "Maximum retries:",
        MAX_RETRIES
    )

    print(
        "Total samples:",
        total_samples
    )

    # ----------------------------------------------
    # Create directories
    # ----------------------------------------------

    os.makedirs(
        AUDIO_DIR,
        exist_ok=True
    )

    # ----------------------------------------------
    # Create Dataset Metadata
    # ----------------------------------------------

    samples = []

    sample_id = 1

    for voice in VOICES:

        voice_name = (
            voice.split("-")[-1]
                .replace("Neural", "")
        )

        voice_dir = os.path.join(
            AUDIO_DIR,
            voice_name
        )

        os.makedirs(
            voice_dir,
            exist_ok=True
        )

        for rate in RATES:

            for pitch in PITCHES:

                for command in commands:
                    # ------------------------------
                    # Safe command name
                    # ------------------------------

                    safe_command = (
                        command.lower()
                            .replace(",", "")
                            .replace("(", "")
                            .replace(")", "")
                            .replace("/", "_")
                    )

                    # ------------------------------
                    # Parameter names
                    # ------------------------------

                    rate_name = (
                        rate
                            .replace("%", "")
                            .replace("+", "")
                    )

                    pitch_name = (
                        pitch
                            .replace("Hz", "")
                            .replace("+", "")
                    )

                    # ------------------------------
                    # Filename
                    # ------------------------------

                    filename = (
                        f"{safe_command} "
                        f"{voice_name.lower()} "
                        f"r{rate_name} "
                        f"p{pitch_name}.mp3"
                    )

                    output_file = os.path.join(
                        voice_dir,
                        filename
                    )

                    # ------------------------------
                    # Metadata
                    # ------------------------------

                    samples.append({
                        "id": sample_id,
                        "audio": output_file.replace("\\", "/"),
                        "audio_system_path": output_file,
                        "ground_truth": command,
                        "voice": voice,
                        "rate": rate,
                        "pitch": pitch,
                        "volume": VOLUME
                    })

                    sample_id += 1

    # ----------------------------------------------
    # Semaphore
    # ----------------------------------------------

    semaphore = asyncio.Semaphore(
        MAX_CONCURRENT
    )

    # ----------------------------------------------
    # Progress Bar
    # ----------------------------------------------

    progress_bar = tqdm(
        total=total_samples,
        desc="Checking / Generating Dataset",
        unit="audio"
    )

    # ----------------------------------------------
    # Create Tasks
    # ----------------------------------------------

    tasks = [
        asyncio.create_task(
            generate_sample(
                sample,
                semaphore,
                progress_bar
            )
        )
        for sample in samples
    ]

    # ----------------------------------------------
    # Run Tasks
    # ----------------------------------------------

    results = await asyncio.gather(
        *tasks
    )

    progress_bar.close()

    # ----------------------------------------------
    # Process Results
    # ----------------------------------------------

    dataset = []
    failed_samples = []

    skipped_count = 0
    generated_count = 0

    for sample in results:

        if sample["success"]:

            if sample["skipped"]:
                skipped_count += 1
            else:
                generated_count += 1

            # 删除内部字段
            sample.pop(
                "audio_system_path",
                None
            )

            sample.pop(
                "success",
                None
            )

            sample.pop(
                "skipped",
                None
            )

            dataset.append(sample)

        else:

            failed_samples.append({
                "id": sample["id"],
                "ground_truth": sample["ground_truth"],
                "voice": sample["voice"],
                "rate": sample["rate"],
                "pitch": sample["pitch"],
                "error": sample.get(
                    "error",
                    "Unknown error"
                )
            })

    # ----------------------------------------------
    # Save Dataset JSON
    # ----------------------------------------------

    with open(
            DATASET_FILE,
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            dataset,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print("\nDataset generation completed.")

    print(
        "Existing audio skipped:",
        skipped_count
    )

    print(
        "New audio generated:",
        generated_count
    )

    print(
        "Successfully available:",
        len(dataset)
    )

    print(
        "Failed:",
        len(failed_samples)
    )

    print(
        "Dataset file:",
        DATASET_FILE
    )

    # ----------------------------------------------
    # Failed Samples
    # ----------------------------------------------

    if failed_samples:

        print("\nFailed samples:")

        for sample in failed_samples:
            print(
                f'ID {sample["id"]} | '
                f'{sample["voice"]} | '
                f'{sample["rate"]} | '
                f'{sample["pitch"]} | '
                f'{sample["ground_truth"]} | '
                f'Error: {sample["error"]}'
            )


# ==================================================
# 7. Run
# ==================================================

if __name__ == "__main__":
    asyncio.run(main())
