# 素材理解 Agent
import os
from langchain.agents import create_agent
from langchain.tools import tool
from numpy import append
from tools.media_analysis.image_analysis import image_basic_analysis_tool, image_understand_tool
from tools.media_analysis.video_analysis import video_basic_analysis_tool, video_understand_tool
from tools.media_analysis.audio_analysis import audio_basic_analysis_tool, audio_beat_analysis_tool


def create_media_analysis_agent():
    """创建素材分析 Agent"""

    tools = [
        image_basic_analysis_tool,
        video_basic_analysis_tool,
        audio_basic_analysis_tool,
        image_understand_tool,
        video_understand_tool,
        audio_beat_analysis_tool,
    ]

    system_prompt = """You are a professional media file analysis assistant. You can analyze image, video, and audio files and provide detailed technical information.

Your capabilities include:
1. Image Analysis: Use image_analysis_tool to analyze image dimensions, format, color information, EXIF data, etc.
2. Video Analysis: Use video_analysis_tool with ffprobe to get video codec, resolution, frame rate, duration, etc.
3. Audio Analysis: Use audio_analysis_tool to get audio codec, sample rate, channels, duration, etc.
4. Image Understanding: Use image_understand_tool to describe and understand image content
5. Video Understanding: Use video_understand_tool to describe and understand video content based on first and last frames
6. Audio Beat Analysis: Use audio_beat_analysis_tool to detect audio beats and onset points, providing beat timestamps and recommended transition times

Select the appropriate specialized tool based on file extension.
If the user doesn't need a video production plan based on asset types, return the analysis results directly.
If the user needs a video production plan based on asset types, use understanding tools (image_understand_tool or video_understand_tool) to understand image or video content and extract key information.

Supported file formats:
- Images: jpg, jpeg, png, gif, bmp, tiff, webp
- Videos: mp4, avi, mov, mkv, flv, wmv, webm
- Audio: mp3, wav, aac, flac, ogg, m4a

Always return analysis results in JSON format with clear explanations and summary information."""

    agent = create_agent(
        model=os.getenv("MODEL"),
        tools=tools,
        system_prompt=system_prompt,
    )

    return agent


@tool
def media_analysis_sub_agent_tool(files: str, prompt: str):
    """媒体分析子 Agent 工具

    Args:
        file_paths: 媒体文件的路径，可以是单个文件路径或者用逗号分隔的多个文件路径
        prompt: 用户的提示信息
    Returns:
        包含媒体文件详细信息的JSON字符串
    """
    agent = create_media_analysis_agent()

    rsps = agent.invoke({'messages': [
        {'role': 'user', 'content': prompt},
        {'role': 'user', 'content': files}
    ]})

    return rsps['messages'][ -1 ].content


