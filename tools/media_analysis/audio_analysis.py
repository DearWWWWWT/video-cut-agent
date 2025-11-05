# 音频分析工具
import json
import os
import subprocess
from typing import Optional
from langchain.tools import tool

try:
    import librosa  # 高级音频分析库
except ImportError:  # 延迟导入失败处理
    librosa = None


@tool
def audio_basic_analysis_tool(audio_path: str) -> str:
    """
    使用 ffprobe 分析音频文件，返回音频的基础信息

    Args:
        audio_path: 音频文件的路径

    Returns:
        包含音频信息的JSON字符串
    """
    try:
        if not os.path.exists(audio_path):
            return json.dumps({"error": f"文件不存在: {audio_path}"}, ensure_ascii=False)

        # 使用 ffprobe 获取音频信息
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            audio_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')

        if result.returncode != 0:
            return json.dumps({"error": f"ffprobe 执行失败: {result.stderr}"}, ensure_ascii=False)

        # 解析 ffprobe 输出
        probe_data = json.loads(result.stdout)

        # 提取关键信息
        info = {
            "file_path": audio_path,
            "file_name": os.path.basename(audio_path),
            "file_size_bytes": os.path.getsize(audio_path),
            "file_size_mb": round(os.path.getsize(audio_path) / (1024 * 1024), 2)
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

        # 音频流信息
        audio_streams = []

        for stream in probe_data.get('streams', []):
            if stream.get('codec_type') == 'audio':
                audio_stream = {
                    "index": stream.get('index'),
                    "codec_name": stream.get('codec_name'),
                    "codec_long_name": stream.get('codec_long_name'),
                    "sample_rate": int(stream.get('sample_rate', 0)) if stream.get('sample_rate') else None,
                    "channels": stream.get('channels'),
                    "channel_layout": stream.get('channel_layout'),
                    "bit_rate": int(stream.get('bit_rate', 0)) if stream.get('bit_rate') else None,
                    "bits_per_sample": stream.get('bits_per_sample'),
                    "duration": float(stream.get('duration', 0)) if stream.get('duration') else None
                }
                audio_streams.append(audio_stream)

        info["audio_streams"] = audio_streams
        info["stream_count"] = len(audio_streams)

        # 如果有音频流，提取主要音频信息到顶层
        if audio_streams:
            main_stream = audio_streams[0]  # 通常第一个是主要音频流
            info["main_audio"] = {
                "codec": main_stream["codec_name"],
                "sample_rate_hz": main_stream["sample_rate"],
                "channels": main_stream["channels"],
                "channel_layout": main_stream["channel_layout"],
                "bit_rate_bps": main_stream["bit_rate"]
            }

        return json.dumps(info, ensure_ascii=False, indent=2)

    except FileNotFoundError:
        return json.dumps({"error": "ffprobe 未找到，请确保已安装 FFmpeg"}, ensure_ascii=False)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"解析 ffprobe 输出失败: {str(e)}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"音频分析失败: {str(e)}"}, ensure_ascii=False)


@tool
def audio_beat_analysis_tool(audio_path: str, max_beats: Optional[int] = None) -> str:
    """节拍/拍点检测工具（基于 librosa）。

    参数:
        audio_path: 音频或视频文件路径（会尝试抽取音频部分）。
        max_beats: 返回的最大节拍数量（截断，防止超长）。

    返回 JSON:
        {
          "file_path": str,
          "tempo_bpm": float | null,          # 估计节拍速度
          "beat_times": [float,...],         # 秒级节拍时间点
          "onset_times": [float,...],        # 声学爆发点（候选转场）
          "beat_interval_stats": {          # 节拍间隔统计（稳定性评估）
              "count": int,
              "mean": float,
              "std": float,
              "min": float,
              "max": float
          },
          "recommended_cut_times": [float,...],  # 推荐转场时间（同 beat_times，可后续策略拓展）
          "duration_sec": float,
          "notes": str
        }

    说明:
        1. 若未安装 librosa，会返回错误提示。
        2. 对较长音频 (>10min) 会只分析前 10 分钟以加速。
        3. 若直接加载失败，尝试使用 ffmpeg 抽取为临时 wav 再加载。
    """
    try:
        if not os.path.exists(audio_path):
            return json.dumps({"error": f"文件不存在: {audio_path}"}, ensure_ascii=False)
        if librosa is None:
            return json.dumps({"error": "未安装 librosa，请在 requirements.txt 中添加 librosa"}, ensure_ascii=False)

        # 尝试直接加载
        y, sr = _safe_librosa_load(audio_path)
        if y is None:
            return json.dumps({"error": f"无法加载音频: {audio_path}"}, ensure_ascii=False)

        duration = librosa.get_duration(y=y, sr=sr)
        notes = []
        # 裁剪超长
        if duration > 600:  # >10min 只分析前10分钟
            max_samples = int(sr * 600)
            y = y[:max_samples]
            duration = librosa.get_duration(y=y, sr=sr)
            notes.append("裁剪至前10分钟用于加速")

        # Onset 强度
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr).tolist()

        # 节拍检测
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

        if max_beats and len(beat_times) > max_beats:
            beat_times = beat_times[:max_beats]
            notes.append(f"截断节拍至 {max_beats} 个")

        # 间隔统计
        beat_interval_stats = {}
        if len(beat_times) >= 2:
            import numpy as np
            intervals = np.diff(beat_times)
            beat_interval_stats = {
                "count": int(len(intervals)),
                "mean": float(intervals.mean()),
                "std": float(intervals.std()),
                "min": float(intervals.min()),
                "max": float(intervals.max()),
            }
            # 稳定性提示
            if intervals.std() / (intervals.mean() + 1e-9) < 0.15:
                notes.append("节拍较稳定，可作为转场主参考")
            else:
                notes.append("节拍波动较大，建议人工二次筛选")
        else:
            notes.append("节拍点过少，可能是纯环境音或低动态内容")

        result = {
            "file_path": audio_path,
            "tempo_bpm": float(tempo) if tempo else None,
            "beat_times": beat_times,
            "onset_times": onset_times,
            "beat_interval_stats": beat_interval_stats,
            "recommended_cut_times": beat_times,  # 当前策略直接使用节拍
            "duration_sec": float(duration),
            "notes": "; ".join(notes) if notes else ""
        }
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": f"节拍分析失败: {e}"}, ensure_ascii=False)


def _safe_librosa_load(path: str):
    """安全加载，必要时用 ffmpeg 抽取音频到临时 wav。"""
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        return y, sr
    except Exception:
        # 尝试使用 ffmpeg 抽取
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=True) as tmp:
                cmd = [
                    'ffmpeg', '-y', '-i', path,
                    '-vn', '-ac', '1', '-ar', '44100', '-f', 'wav', tmp.name
                ]
                subprocess.run(cmd, capture_output=True)
                y, sr = librosa.load(tmp.name, sr=None, mono=True)
                return y, sr
        except Exception:
            return None, None


def format_duration(seconds):
    """格式化时长为 HH:MM:SS 格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millisecs:03d}"


if __name__ == "__main__":
    # 测试
    test_path = "test.mp3"
    result = audio_basic_analysis_tool.invoke(test_path)
    print(result)
    # 节拍测试

    print(audio_beat_analysis_tool.invoke(test_path))
