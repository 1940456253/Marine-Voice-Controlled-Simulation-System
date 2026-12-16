import asyncio
import edge_tts


def text_to_speech(
        text,  # 输入文本，例如 "Full ahead"

        voice="en-US-GuyNeural",  # 音色 / 说话人
        # 可选例如：
        # "en-US-GuyNeural"      美国英语 男声
        # "en-US-JennyNeural"    美国英语 女声
        # "en-GB-RyanNeural"     英国英语 男声
        # "en-GB-SoniaNeural"    英国英语 女声
        # "en-AU-WilliamNeural"  澳大利亚英语 男声
        # "en-AU-NatashaNeural"  澳大利亚英语 女声
        # "en-IN-PrabhatNeural"  印度英语 男声
        # "en-IN-NeerjaNeural"   印度英语 女声

        rate="+0%",  # 语速
        # "-30%" = 较慢
        # "-20%" = 慢
        # "+0%"  = 正常
        # "+20%" = 快
        # "+30%" = 较快

        pitch="+0Hz",  # 音高
        # "-20Hz" = 较低
        # "-10Hz" = 稍低
        # "+0Hz"  = 正常
        # "+10Hz" = 稍高
        # "+20Hz" = 较高

        volume="+0%",  # 音量
        # "-20%" = 较小
        # "-10%" = 稍小
        # "+0%"  = 正常
        # "+10%" = 稍大
        # "+20%" = 较大

):
    # --------------------------------------------------
    # 1. 从完整 Voice 名称中提取人名
    # en-US-JennyNeural -> Jenny
    # --------------------------------------------------
    voice_name = voice.split("-")[-1].replace("Neural", "").lower()

    # --------------------------------------------------
    # 2. 清理参数中的单位
    # -20%  -> -20
    # -10Hz -> -10
    # +10%  -> 10
    # --------------------------------------------------
    rate_name = rate.replace("%", "").replace("+", "")
    pitch_name = pitch.replace("Hz", "").replace("+", "")
    volume_name = volume.replace("%", "").replace("+", "")

    # --------------------------------------------------
    # 3. 自动生成文件名
    # 例如：
    # full ahead jenny -20-1010.mp3
    # --------------------------------------------------
    output_file = (
        f"{text.lower()} "
        f"{voice_name} "
        f"{rate_name}{pitch_name}{volume_name}.mp3"
    )

    # --------------------------------------------------
    # 4. TTS
    # --------------------------------------------------
    # Edge-TTS 异步生成部分
    async def generate():
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume
        )

        await communicate.save(output_file)

    # 在普通函数内部执行异步任务
    asyncio.run(generate())

    return output_file

# 以下是使用案例
# text_to_speech(text="Full ahead",
#                voice="en-US-JennyNeural",
#                rate="0%",
#                pitch="0Hz",
#                volume="0%"
#                )
