# 视频分析工具
import json
import os
import subprocess
from langchain.tools import tool
from PIL import Image
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage
import io
import base64


@tool
def video_basic_analysis_tool(video_path: str) -> str:
    """
    使用 ffprobe 分析视频文件，返回视频的基础信息

    Args:
        video_path: 视频文件的路径

    Returns:
        包含视频信息的JSON字符串
    """
    try:
        if not os.path.exists(video_path):
            return json.dumps({"error": f"文件不存在: {video_path}"}, ensure_ascii=False)

        # 使用 ffprobe 获取视频信息
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            video_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')

        if result.returncode != 0:
            return json.dumps({"error": f"ffprobe 执行失败: {result.stderr}"}, ensure_ascii=False)

        # 解析 ffprobe 输出
        probe_data = json.loads(result.stdout)

        # 提取关键信息
        info = {
            "file_path": video_path,
            "file_name": os.path.basename(video_path),
            "file_size_bytes": os.path.getsize(video_path),
            "file_size_mb": round(os.path.getsize(video_path) / (1024 * 1024), 2)
        }

        # 格式信息
        if 'format' in probe_data:
            format_info = probe_data['format']
            info["format"] = {
                "format_name": format_info.get('format_name', ''),
                "format_long_name": format_info.get('format_long_name', ''),
                "duration": float(format_info.get('duration', 0)),
                "duration_formatted": format_duration(float(format_info.get('duration', 0))),
                "bit_rate": int(format_info.get('bit_rate', 0)) if format_info.get('bit_rate') else None
            }

        # 流信息
        video_streams = []
        audio_streams = []

        for stream in probe_data.get('streams', []):
            if stream.get('codec_type') == 'video':
                video_stream = {
                    "index": stream.get('index'),
                    "codec_name": stream.get('codec_name'),
                    "codec_long_name": stream.get('codec_long_name'),
                    "width": stream.get('width'),
                    "height": stream.get('height'),
                    "aspect_ratio": calculate_aspect_ratio(stream.get('width'), stream.get('height')),
                    "frame_rate": parse_frame_rate(stream.get('r_frame_rate', '0/1')),
                    "pixel_format": stream.get('pix_fmt'),
                    "bit_rate": int(stream.get('bit_rate', 0)) if stream.get('bit_rate') else None
                }
                video_streams.append(video_stream)

            elif stream.get('codec_type') == 'audio':
                audio_stream = {
                    "index": stream.get('index'),
                    "codec_name": stream.get('codec_name'),
                    "codec_long_name": stream.get('codec_long_name'),
                    "sample_rate": int(stream.get('sample_rate', 0)) if stream.get('sample_rate') else None,
                    "channels": stream.get('channels'),
                    "channel_layout": stream.get('channel_layout'),
                    "bit_rate": int(stream.get('bit_rate', 0)) if stream.get('bit_rate') else None
                }
                audio_streams.append(audio_stream)

        info["video_streams"] = video_streams
        info["audio_streams"] = audio_streams
        info["stream_count"] = {
            "video": len(video_streams),
            "audio": len(audio_streams),
            "total": len(probe_data.get('streams', []))
        }

        return json.dumps(info, ensure_ascii=False, indent=2)

    except FileNotFoundError:
        return json.dumps({"error": "ffprobe 未找到，请确保已安装 FFmpeg"}, ensure_ascii=False)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"解析 ffprobe 输出失败: {str(e)}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"视频分析失败: {str(e)}"}, ensure_ascii=False)


@tool
def video_understand_tool(video_path: str) -> str:
    """
    对视频的首帧和尾帧进行简单理解，返回描述信息
    Args:
        video_path: 视频文件路径
    Returns:
        包含首帧和尾帧描述的字符串
    """
    try:
        import cv2
        if not os.path.exists(video_path):
            return f"文件不存在: {video_path}"
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return f"无法打开视频: {video_path}"
        # 获取总帧数
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # 读取首帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret1, frame1 = cap.read()
        # 读取尾帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames-1))
        ret2, frame2 = cap.read()
        cap.release()
        if not (ret1 and ret2):
            return "无法读取首帧或尾帧"
        # 转为 PIL Image
        img1 = Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
        img2 = Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))
        # 编码为 base64
        def img_to_base64(img):
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode()
        base64_1 = img_to_base64(img1)
        base64_2 = img_to_base64(img2)
        # 构造 LLM 输入
        llm = init_chat_model(model=os.getenv("MODEL"))
        system_message = SystemMessage(content=(
            "You are a professional video frame understanding assistant. IMPORTANT: You are ONLY given the FIRST frame and the LAST frame of an entire video – no middle frames are available."
            "\n\nYour task is provide a clear, concise, factual description the video, you need to guess the hidden details."
        ))
        human_message = HumanMessage(content=[
            {"type": "image", "base64": base64_1, "mime_type": "image/jpeg", "description": "首帧"},
            {"type": "image", "base64": base64_2, "mime_type": "image/jpeg", "description": "尾帧"}
        ])
        rsps = llm.invoke([
            system_message,
            human_message
        ])
        return rsps.content
    except Exception as e:
        return f"视频理解失败: {str(e)}"


def format_duration(seconds):
    """格式化时长为 HH:MM:SS 格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millisecs:03d}"


def calculate_aspect_ratio(width, height):
    """计算宽高比"""
    if not width or not height:
        return None
    return round(width / height, 2)


def parse_frame_rate(frame_rate_str):
    """解析帧率字符串"""
    try:
        if '/' in frame_rate_str:
            num, den = frame_rate_str.split('/')
            return round(float(num) / float(den), 2)
        return float(frame_rate_str)
    except:
        return None

