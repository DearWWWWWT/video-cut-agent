"""
视频合成工具 - 基于 MoviePy 2.x
====================================

本模块使用 MoviePy 库实现视频合成功能，支持：
- 多轨道（Track）、多镜头（Shot）、多素材（Clip）的三层结构
- 文字叠加（支持自动缩放以适应屏幕）
- 转场效果（淡入淡出、交叉淡化、滑动）
- 音频混合（支持轨道级和镜头级音频，带淡入淡出效果）
- 缩放动画（zoom_in, zoom_out）

架构说明：
----------
VideoSynthesisData (根对象)
  └─ VideoSynthesisSettings (视频设置：分辨率、帧率、格式)
  └─ TrackInfo[] (轨道列表，从底到顶叠加)
      ├─ ShotInfo[] (镜头列表，时间轴上连续播放)
      │   ├─ ClipInfo[] (素材列表：颜色/图片/视频，从底到顶叠加)
      │   ├─ TextInfo[] (文字叠加列表)
      │   └─ AudioClipInfo[] (镜头级音频列表)
      ├─ TransitionInfo[] (镜头间转场效果)
      └─ AudioClipInfo[] (轨道级音频列表，跨越多个镜头)

已知问题：
---------

1. 资源清理：
   - MoviePy 清理资源时可能抛出 OSError (句柄无效)
   - 这是 MoviePy 的已知问题，不影响视频生成
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal
import json
import os
import uuid
from langchain.tools import tool
import moviepy as mp
import numpy as np


# =========================
# 核心设置类
# =========================
@dataclass
class VideoSynthesisSettings:
    """视频输出设置

    Attributes:
        fps: 帧率，推荐 24
        width: 视频宽度（像素）
        height: 视频高度（像素）
        output_format: 输出格式 (mp4, mov, webm)
    """
    fps: int  # 推荐: 24
    width: int
    height: int
    output_format: str  # mp4, mov, webm

# =========================
# 类型定义 - 仅包含 MoviePy 兼容的功能
# =========================
ClipInputType = Literal["color", "image", "video"]
"""素材类型：color=纯色, image=图片, video=视频"""

AspectMode = Literal["none", "fit", "fill"]
"""纵横比模式：none=保持原始, fit=等比缩放适应, fill=拉伸填充"""

ZoomType = Literal["none", "zoom_in", "zoom_out"]
"""缩放动画：zoom_in=从1x到1.3x, zoom_out=从1.3x到1x"""

TransitionType = Literal["none", "fade", "cross", "slide_left", "slide_right"]
"""转场效果：fade=淡出淡入, cross=交叉淡化, slide=滑动"""

AudioEffectType = Literal["none", "fade_in", "fade_out", "fade_in_out"]
"""音频效果：淡入/淡出"""

AudioInputType = Literal["audio", "video"]
"""音频输入：audio=音频文件, video=从视频提取音频"""

FontType = Literal["NotoSansSC-Bold", "NotoSansSC-Regular", "YouSheBiaoTiHei"]
"""可用字体：项目 resources/fonts 目录中的字体"""

# =========================
# 数据结构（从叶子到根）
# =========================
@dataclass
class TextStyle:
    """文字样式配置

    注意事项：
    - 简化流程，font 字段只能使用 resources/fonts 目录中的字体
    - 通过 margin 指定的安全区域内绘制文字
    - auto_shrink=True 时会在 margin 框内自动缩小字号
    """
    alignment: Literal["center", "left", "right", "top", "bottom"] = "center"  # 水平对齐方式
    color: str = "#000000"  # 十六进制颜色#RRGGBB
    font: FontType = "NotoSansSC-Regular"  # 字体：从范围内选择字体，支持中文和英文
    fontsize: int = 48  # 字号：会自动缩小以适应屏幕
    stroke_color: Optional[str] = None  # 描边颜色
    stroke_width: float = 0.0  # 描边宽度（像素）
    margin: tuple[int, int, int, int] = (0, 0, 0, 0)  # 文字框边距：left, right, top, bottom
    auto_shrink: bool = False  # 根据框尺寸自动缩小字号

@dataclass
class TextInfo:
    """文字叠加层

    Attributes:
        text: 文字内容
        start: 开始时间（秒，相对于所属 shot 的开始时间）
        duration: 持续时间（秒）
        style: 文字样式
    """
    text: str = ""
    start: float = 0.0
    duration: float = 0.0
    style: TextStyle = field(default_factory=TextStyle)

@dataclass
class ClipInfo:
    """视觉素材层（颜色/图片/视频）

    Attributes:
        input_type: 素材类型 (color/image/video)
        input: 素材输入
            - color: 十六进制颜色，如 '#FF0000'
            - image: 图片文件路径
            - video: 视频文件路径
        loop: 视频循环播放（当 duration > 视频长度时）
        aspect_mode: 纵横比模式 (none/fit/fill)
        start: 开始时间（秒，相对于 shot）
        duration: 持续时间（秒）
        zoom: 缩放动画 (none/zoom_in/zoom_out)
    """
    input_type: ClipInputType = "color"
    input: str = None
    loop: bool = False
    aspect_mode: AspectMode = "none"
    start: float = 0.0
    duration: float = 0.0
    zoom: ZoomType = "none"

@dataclass
class TransitionInfo:
    """镜头间转场效果

    Attributes:
        type: 转场类型 (none/fade/cross/slide_left/slide_right)
        duration: 转场时长（秒）
    """
    type: TransitionType = "none"
    duration: float = 0.0

@dataclass
class AudioEffectInfo:
    """音频淡入淡出效果

    Attributes:
        type: 效果类型 (none/fade_in/fade_out/fade_in_out)
        duration: 效果时长（秒），会被限制在音频时长的 50% 以内
    """
    type: AudioEffectType = "none"
    duration: float = 0.0

@dataclass
class AudioClipInfo:
    """音频片段（可附加到 Track 或 Shot）

    时间规则：
    - start: 相对于父级（Track 或 Shot）的开始时间（秒）
    - duration: 请求的播放时长（会被截断以不超出父级边界）
    - 实际播放不会超出父级的时间范围

    Attributes:
        input: 音频或视频文件路径
        media_type: 媒体类型 (audio/video)
            - audio: 直接加载音频文件
            - video: 从视频文件提取音频流（如果没有音频流则跳过）
        start: 开始时间（相对于父级）
        duration: 持续时间（秒）
        effect: 淡入淡出效果
    """
    input: str = ""
    media_type: AudioInputType = "audio"
    start: float = 0.0
    duration: float = 0.0
    effect: AudioEffectInfo = field(default_factory=AudioEffectInfo)

@dataclass
class ShotInfo:
    """镜头（Shot）：一个时间段，包含多层素材和文字

    渲染顺序：
    1. clips 从底到顶叠加（索引越大越靠上）
    2. texts 渲染在最顶层

    Attributes:
        duration: 镜头时长（秒）
        clips: 视觉素材列表（从底到顶渲染）
        texts: 文字叠加列表
        audios: 镜头级音频列表（时间相对于镜头开始）
    """
    duration: float = 0.0
    clips: List[ClipInfo] = field(default_factory=list)
    texts: List[TextInfo] = field(default_factory=list)
    audios: List[AudioClipInfo] = field(default_factory=list)

@dataclass
class TrackInfo:
    """轨道（Track）：一系列连续的镜头，带转场效果

    时间轴计算：
    - Track 总时长 = sum(shot.duration)（转场不增加时长）
    - 轨道级音频的 start 相对于轨道开始（时间0）

    Attributes:
        shots: 镜头列表（按时间顺序播放）
        transitions: 转场列表（最多 len(shots)-1 个）,第i个转场会应用在shot[i]和shot[i+1]之间，例如transitions[0]是shot[0]和shot[1]之间的转场
        audios: 轨道级音频列表（跨越多个镜头）
    """
    shots: List[ShotInfo] = field(default_factory=list)
    transitions: List[TransitionInfo] = field(default_factory=list)
    audios: List[AudioClipInfo] = field(default_factory=list)

# =========================
# 根数据结构
# =========================
@dataclass
class VideoSynthesisData:
    """视频合成数据（根对象）

    完整的层级结构：
    VideoSynthesisData
      ├─ VideoSynthesisSettings (视频设置)
      └─ TrackInfo[] (轨道列表，多个轨道从底到顶叠加)
          ├─ ShotInfo[] (镜头列表，时间轴上连续播放)
          │   ├─ ClipInfo[] (素材列表，从底到顶叠加)
          │   ├─ TextInfo[] (文字叠加)
          │   └─ AudioClipInfo[] (镜头级音频)
          ├─ TransitionInfo[] (镜头间转场)
          └─ AudioClipInfo[] (轨道级音频，跨镜头)

    Attributes:
        settings: 视频输出设置
        tracks: 轨道列表（多轨道像 Photoshop 图层一样叠加）
    """
    settings: VideoSynthesisSettings
    tracks: List[TrackInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转换为字典"""
        return asdict(self)

    def to_json(self, **json_kwargs) -> str:
        """转换为 JSON 字符串"""
        return json.dumps(self.to_dict(), **json_kwargs)


# =========================
# 辅助函数
# =========================
def _normalize_audio_clip(ac: AudioClipInfo, parent_length: float):
    """规范化音频片段的时间参数，确保在父级边界内

    规则：
    - start 不能为负
    - duration 不能超出父级剩余时长
    - 效果时长不能超过音频时长的 50%

    Args:
        ac: 音频片段对象（会被就地修改）
        parent_length: 父级（Track 或 Shot）的总时长
    """
    ac.start = max(0.0, float(ac.start))
    remaining = max(0.0, parent_length - ac.start)
    if ac.duration <= 0 or ac.duration > remaining:
        ac.duration = remaining

    # 限制效果时长在音频时长的 50% 以内
    if ac.effect and ac.effect.duration > 0:
        max_effect = ac.duration * 0.5
        ac.effect.duration = min(ac.effect.duration, max_effect)


def _normalize_audio(data: VideoSynthesisData):
    """规范化所有音频片段，确保时间参数合法

    处理顺序：
    1. 计算每个 Track 的总时长（所有 Shot 的 duration 之和）
    2. 规范化 Track 级音频（相对于 Track 开始）
    3. 规范化 Shot 级音频（相对于 Shot 开始）

    Args:
        data: 视频合成数据（会被就地修改）
    """
    for track in data.tracks:
        # 计算轨道总时长
        track_length = sum(max(0.0, shot.duration) for shot in track.shots)

        # 规范化轨道级音频
        for ac in track.audios:
            _normalize_audio_clip(ac, track_length)

        # 规范化镜头级音频
        for shot in track.shots:
            for ac in shot.audios:
                _normalize_audio_clip(ac, shot.duration)


def _create_clip_from_info(clip_info: ClipInfo, settings: VideoSynthesisSettings):
    """根据 ClipInfo 创建 MoviePy 视频片段

    处理三种素材类型：
    1. color: 纯色背景（十六进制颜色码，如 #FF0000）
    2. image: 图片素材（支持常见图片格式）
    3. video: 视频素材（支持循环播放）

    容错处理：
    - 文件不存在时使用黑色背景代替
    - duration 自动限制为非负值

    Args:
        clip_info: 素材信息
        settings: 视频输出设置（获取目标分辨率）

    Returns:
        MoviePy VideoClip 对象
    """
    duration = max(0.0, clip_info.duration)

    if clip_info.input_type == "color":
        # 纯色背景
        color = clip_info.input or "#000000"
        # 将十六进制颜色转换为 RGB 元组
        color = color.lstrip('#')
        rgb = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
        clip = mp.ColorClip(size=(settings.width, settings.height), color=rgb, duration=duration)

    elif clip_info.input_type == "image":
        # 图片素材
        if not clip_info.input or not os.path.exists(clip_info.input):
            # 文件不存在时降级为黑色背景
            clip = mp.ColorClip(size=(settings.width, settings.height), color=(0, 0, 0), duration=duration)
        else:
            clip = mp.ImageClip(clip_info.input, duration=duration)

    elif clip_info.input_type == "video":
        # 视频素材
        if not clip_info.input or not os.path.exists(clip_info.input):
            clip = mp.ColorClip(size=(settings.width, settings.height), color=(0, 0, 0), duration=duration)
        else:
            video = mp.VideoFileClip(clip_info.input)

            # 循环播放处理
            if clip_info.loop and duration > video.duration:
                # 视频不够长时循环播放到目标时长
                video = video.with_effects([mp.vfx.Loop(duration=duration)])
            else:
                # 截取前 duration 秒（不超过视频实际长度）
                video = video.subclipped(0, min(duration, video.duration))

            clip = video
    else:
        # 未知类型，降级为黑色背景
        clip = mp.ColorClip(size=(settings.width, settings.height), color=(0, 0, 0), duration=duration)

    # 适配模式处理
    if clip_info.aspect_mode == "fit":
        # 等比缩放到适合画面，居中显示（可能有黑边）
        clip = clip.resized(height=settings.height) if clip.h > clip.w else clip.resized(width=settings.width)
        clip = clip.with_position("center")
    elif clip_info.aspect_mode == "fill":
        # 强制拉伸到目标尺寸（可能变形）
        clip = clip.resized((settings.width, settings.height))

    # 缩放动画处理
    if clip_info.zoom == "zoom_in":
        # t 从 0 到 duration，缩放从 1.0x 到 1.3x（匀速放大）
        clip = clip.resized(lambda t: 1 + 0.3 * t / duration)
    elif clip_info.zoom == "zoom_out":
        # t 从 0 到 duration，缩放从 1.3x 到 1.0x（匀速缩小）
        clip = clip.resized(lambda t: 1.3 - 0.3 * t / duration)

    return clip.with_start(clip_info.start).with_duration(duration)


def _create_text_clip(text_info: TextInfo, settings: VideoSynthesisSettings):
    """创建文字片段，并确保按指定边距渲染完整的文字内容"""
    style = text_info.style

    # 获取项目根目录并构建字体路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fonts_dir = os.path.join(project_root, "resources", "fonts")

    # 构建字体文件映射
    font_map = {
        "NotoSansSC-Bold": os.path.join(fonts_dir, "NotoSansSC-Bold.ttf"),
        "NotoSansSC-Regular": os.path.join(fonts_dir, "NotoSansSC-Regular.ttf"),
        "YouSheBiaoTiHei": os.path.join(fonts_dir, "YouSheBiaoTiHei.ttf"),
    }

    # 获取字体路径
    fonts_to_try: List[str] = []
    if style.font in font_map:
        font_path = font_map[style.font]
        if os.path.exists(font_path):
            fonts_to_try.append(font_path)

    # 添加所有可用字体作为备选
    for font_path in font_map.values():
        if os.path.exists(font_path) and font_path not in fonts_to_try:
            fonts_to_try.append(font_path)

    # 处理边距，构建文字框尺寸
    # margin 顺序：left, right, top, bottom
    margins = getattr(style, "margin", (0, 0, 0, 0))
    if len(margins) != 4:
        margins = (0, 0, 0, 0)

    def _safe_margin(value) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    left_margin, right_margin, top_margin, bottom_margin = (
        _safe_margin(margins[0]),
        _safe_margin(margins[1]),
        _safe_margin(margins[2]),
        _safe_margin(margins[3]),
    )
    box_width = max(1, settings.width - left_margin - right_margin)
    box_height = max(1, settings.height - top_margin - bottom_margin)

    # 选择水平对齐方式（仅影响 caption 模式内的排版）
    align_map = {"left": "left", "center": "center", "right": "right"}
    caption_align = align_map.get(style.alignment, "center")

    fontsize = max(1, int(style.fontsize))
    min_fontsize = 12
    txt_clip = None

    for font_candidate in fonts_to_try:
        fontsize = max(1, int(style.fontsize))
        attempts_left = 10 if style.auto_shrink else 1

        while attempts_left > 0:
            attempts_left -= 1
            try:
                candidate = mp.TextClip(
                    text=text_info.text,
                    font_size=fontsize,
                    color=style.color,
                    font=font_candidate,
                    stroke_color=style.stroke_color,
                    stroke_width=style.stroke_width,
                    method="caption",
                    size=(box_width, box_height),
                    text_align=caption_align,
                )
            except (ValueError, OSError):
                candidate = None

            if candidate is None:
                break  # 当前字体不可用，尝试下一种字体

            if style.auto_shrink and (candidate.w > box_width or candidate.h > box_height) and fontsize > min_fontsize:
                candidate.close()
                shrink_target = int(fontsize * 0.9)
                if shrink_target >= fontsize:
                    shrink_target = fontsize - 1
                fontsize = max(min_fontsize, shrink_target)
                continue

            txt_clip = candidate
            break

        if txt_clip:
            break

    if txt_clip is None:
        # 最终兜底：使用第一个可用的项目字体
        fallback_font = fonts_to_try[0] if fonts_to_try else "Arial"

        try:
            txt_clip = mp.TextClip(
                text=text_info.text,
                font_size=max(min_fontsize, int(style.fontsize)),
                color=style.color,
                font=fallback_font,
                method="caption",
                size=(box_width, box_height),
                text_align=caption_align,
            )
        except Exception:
            txt_clip = mp.TextClip(
                text=text_info.text,
                font_size=min_fontsize,
                color=style.color,
                font=fallback_font,
            )

    # 根据 margin 设置最终位置；margin 全 0 时覆盖整屏
    txt_clip = txt_clip.with_position((left_margin, top_margin))

    txt_clip = txt_clip.with_start(text_info.start).with_duration(text_info.duration)

    return txt_clip


def _create_audio_clip(audio_info: AudioClipInfo):
    """从 AudioClipInfo 创建 MoviePy 音频片段

    支持两种媒体类型：
    1. audio: 直接加载音频文件（.mp3, .wav, .aac 等）
    2. video: 从视频文件提取音频流（如果没有音频流则跳过）

    处理流程：
    1. 加载音频/视频文件
    2. 裁剪到指定 duration（不超过音频实际长度）
    3. 应用淡入淡出效果：
       - fade_in: 仅淡入
       - fade_out: 仅淡出
       - fade_in_out: 同时淡入淡出
    4. 设置开始时间（相对于父级）

    容错处理：
    - 文件不存在返回 None
    - 视频没有音频流返回 None
    - 加载失败打印警告并返回 None

    Args:
        audio_info: 音频片段信息

    Returns:
        MoviePy AudioClip 对象，或 None（失败时）
    """
    if not audio_info.input or not os.path.exists(audio_info.input):
        return None

    try:
        if audio_info.media_type == "video":
            # 从视频提取音频
            video = mp.VideoFileClip(audio_info.input)
            if video.audio is None:
                return None
            audio = video.audio
        else:
            # 直接加载音频文件
            audio = mp.AudioFileClip(audio_info.input)

        # 裁剪到指定时长
        if audio_info.duration > 0:
            audio = audio.subclipped(0, min(audio_info.duration, audio.duration))

        # 应用淡入淡出效果
        effect = audio_info.effect
        if effect and effect.duration > 0:
            if effect.type in ("fade_in", "fade_in_out"):
                audio = audio.with_effects([mp.afx.AudioFadeIn(effect.duration)])
            if effect.type in ("fade_out", "fade_in_out"):
                audio = audio.with_effects([mp.afx.AudioFadeOut(effect.duration)])

        # 设置开始时间
        audio = audio.with_start(audio_info.start)

        return audio
    except Exception as e:
        print(f"Warning: Failed to load audio {audio_info.input}: {e}")
        return None


def _render_shot(shot: ShotInfo, settings: VideoSynthesisSettings):
    """渲染单个镜头为合成视频片段

    渲染流程：
    1. 按顺序添加所有 clips（从底到顶叠加）
    2. 添加所有 texts（渲染在最顶层）
    3. 使用 CompositeVideoClip 合成所有层

    空镜头处理：
    - 如果没有 clips 和 texts，创建黑色背景

    ⚠️ 已知问题：
    - CompositeVideoClip 会裁剪超出画面边界的内容
    - 文字边缘可能被裁剪（见 _create_text_clip 注释）

    Args:
        shot: 镜头信息
        settings: 视频输出设置

    Returns:
        MoviePy CompositeVideoClip 对象
    """
    all_clips = []

    # 添加视觉素材（从底到顶叠加）
    for clip_info in shot.clips:
        clip = _create_clip_from_info(clip_info, settings)
        all_clips.append(clip)

    # 添加文字叠加（在所有素材之上）
    for text_info in shot.texts:
        txt_clip = _create_text_clip(text_info, settings)
        all_clips.append(txt_clip)

    # 合成所有片段
    if not all_clips:
        # 空镜头，创建黑色背景
        all_clips = [mp.ColorClip(size=(settings.width, settings.height), color=(0, 0, 0), duration=shot.duration)]

    composite = mp.CompositeVideoClip(all_clips, size=(settings.width, settings.height))
    composite = composite.with_duration(shot.duration)

    return composite


def _apply_transition(clip1, clip2, transition: TransitionInfo):
    """在两个镜头之间应用转场效果

    支持的转场类型：
    1. none: 无转场，直接拼接
    2. fade: 淡入淡出（前一个淡出，后一个淡入）
    3. cross: 交叉溶解（两个镜头叠加渐变）
    4. slide_left: 左滑（后一个镜头从右侧滑入）
    5. slide_right: 右滑（后一个镜头从左侧滑入）

    转场时长处理：
    - duration <= 0: 视为无转场
    - duration 会被限制为不超过两个镜头的时长

    Args:
        clip1: 前一个镜头
        clip2: 后一个镜头
        transition: 转场信息

    Returns:
        拼接后的 MoviePy VideoClip
    """
    if transition.type == "none" or transition.duration <= 0:
        return mp.concatenate_videoclips([clip1, clip2])

    # 转场时长不能超过任一镜头的长度
    trans_dur = min(transition.duration, clip1.duration, clip2.duration)

    if transition.type == "fade":
        # 淡入淡出转场
        clip1 = clip1.with_effects([mp.vfx.FadeOut(trans_dur)])
        clip2 = clip2.with_effects([mp.vfx.FadeIn(trans_dur)])
        return mp.concatenate_videoclips([clip1, clip2])

    elif transition.type == "cross":
        # 交叉溶解（method="compose" 启用叠加）
        return mp.concatenate_videoclips([clip1, clip2], method="compose")

    elif transition.type == "slide_left":
        # 左滑转场（第二个镜头从右侧滑入）
        w = clip2.w
        clip2 = clip2.with_position(lambda t: (w - w * t / trans_dur, 0) if t < trans_dur else (0, 0))
        return mp.concatenate_videoclips([clip1, clip2])

    elif transition.type == "slide_right":
        # 右滑转场（第二个镜头从左侧滑入）
        w = clip2.w
        clip2 = clip2.with_position(lambda t: (-w + w * t / trans_dur, 0) if t < trans_dur else (0, 0))
        return mp.concatenate_videoclips([clip1, clip2])

    else:
        # 未知转场类型，降级为直接拼接
        return mp.concatenate_videoclips([clip1, clip2])


def _render_track(track: TrackInfo, settings: VideoSynthesisSettings):
    """渲染单个轨道（包含多个镜头和音频）

    处理流程：
    1. 渲染所有镜头（Shot → CompositeVideoClip）
    2. 应用镜头间转场效果：
       - 单个镜头：直接使用
       - 多个镜头：依次应用 transitions 列表中的转场
       - 转场数量不足时自动补充 "none" 转场
    3. 收集所有音频：
       - Shot 级音频：将相对时间转换为绝对时间（累加前面镜头的时长）
       - Track 级音频：直接使用（已经是绝对时间）
    4. 合成音频（CompositeAudioClip）

    空轨道处理：
    - 返回 0.1 秒黑色背景，无音频

    Args:
        track: 轨道信息
        settings: 视频输出设置

    Returns:
        (final_video, final_audio) 元组
        - final_video: MoviePy VideoClip
        - final_audio: MoviePy AudioClip 或 None
    """
    # 渲染所有镜头
    shot_clips = []
    for shot in track.shots:
        shot_clip = _render_shot(shot, settings)
        shot_clips.append(shot_clip)

    if not shot_clips:
        # 空轨道，返回极短黑色背景
        return mp.ColorClip(size=(settings.width, settings.height), color=(0, 0, 0), duration=0.1), None

    # 应用镜头间转场
    if len(shot_clips) == 1:
        final_video = shot_clips[0]
    else:
        # 拼接所有镜头，应用转场效果
        # 如果 transitions 数量不足，自动补充空转场
        transitions = track.transitions + [TransitionInfo()] * (len(shot_clips) - len(track.transitions))
        result = shot_clips[0]
        for i in range(1, len(shot_clips)):
            result = _apply_transition(result, shot_clips[i], transitions[i-1])
        final_video = result

    # 收集所有音频片段
    audio_clips = []

    # Shot 级音频（需要转换为绝对时间）
    shot_start = 0.0
    for shot in track.shots:
        for audio_info in shot.audios:
            audio = _create_audio_clip(audio_info)
            if audio:
                # 将相对于 Shot 的 start 转换为相对于 Track 的绝对时间
                audio = audio.with_start(shot_start + audio_info.start)
                audio_clips.append(audio)
        shot_start += shot.duration

    # Track 级音频（已经是绝对时间）
    for audio_info in track.audios:
        audio = _create_audio_clip(audio_info)
        if audio:
            audio_clips.append(audio)

    # 合成所有音频
    final_audio = None
    if audio_clips:
        final_audio = mp.CompositeAudioClip(audio_clips)

    return final_video, final_audio


def render_video(json_path: str) -> tuple[bool, str, str]:
    """使用 MoviePy 从 JSON 配置渲染视频（主渲染函数）

    完整渲染流程：
    1. 加载 JSON 配置文件（UTF-8 编码）
    2. 解析为 VideoSynthesisData 数据结构
    3. 规范化所有音频片段的时间参数
    4. 创建输出目录：{task_dir}/moviepy_render/
    5. 渲染所有轨道（Track → Video + Audio）
    6. 合成多轨道（像 Photoshop 图层一样叠加）
    7. 合成所有轨道的音频
    8. 写入视频文件：output.{output_format}
    9. 清理资源（关闭所有 clips）

    视频编码：
    - MP4: H.264 视频 + AAC 音频
    - WebM: VP8 视频 + Vorbis 音频

    输出路径：
    - {json_path_dir}/moviepy_render/output.mp4

    Args:
        json_path: video.json 配置文件路径（绝对路径）

    Returns:
        (success, output_path, error_message) 三元组
        - success: 是否成功渲染
        - output_path: 输出视频路径（失败时为空字符串）
        - error_message: 错误信息（成功时为空字符串）
    """
    try:
        # 加载 JSON 配置
        with open(json_path, 'r', encoding='utf-8') as f:
            data_dict = json.load(f)

        # 解析数据结构
        data = _dict_to_video_data(data_dict)

        # 规范化音频时间参数
        _normalize_audio(data)

        # 准备输出目录
        task_dir = os.path.dirname(os.path.abspath(json_path))
        output_dir = os.path.join(task_dir, "moviepy_render")
        os.makedirs(output_dir, exist_ok=True)

        # 渲染所有轨道
        track_clips = []
        all_audio_clips = []

        for track in data.tracks:
            video_clip, audio_clip = _render_track(track, data.settings)
            track_clips.append(video_clip)
            if audio_clip:
                all_audio_clips.append(audio_clip)

        if not track_clips:
            return False, "", "No tracks to render"

        # 合成所有轨道（多轨道像图层一样叠加）
        if len(track_clips) == 1:
            final_video = track_clips[0]
        else:
            final_video = mp.CompositeVideoClip(track_clips, size=(data.settings.width, data.settings.height))

        # 附加音频
        if all_audio_clips:
            final_audio = mp.CompositeAudioClip(all_audio_clips)
            final_video = final_video.with_audio(final_audio)

        # 写入视频文件
        output_path = os.path.join(output_dir, f"output.{data.settings.output_format}")
        final_video.write_videofile(
            output_path,
            fps=data.settings.fps,
            codec='libx264' if data.settings.output_format == 'mp4' else 'libvpx',
            audio_codec='aac' if data.settings.output_format == 'mp4' else 'libvorbis',
            logger=None  # 禁用 MoviePy 日志输出
        )

        # 清理资源
        final_video.close()
        for clip in track_clips:
            clip.close()

        return True, output_path, ""

    except Exception as e:
        import traceback
        error_msg = f"Error rendering video: {e}\n{traceback.format_exc()}"
        return False, "", error_msg


def _dict_to_video_data(d: dict) -> VideoSynthesisData:
    """将字典转换为 VideoSynthesisData 数据结构

    递归解析 JSON 字典，构建完整的数据对象树：
    settings → tracks → shots → clips/texts/audios

    处理步骤：
    1. 解析 settings（视频输出配置）
    2. 遍历所有 tracks（轨道）：
       a. 遍历所有 shots（镜头）：
          - 解析 clips（素材列表）
          - 解析 texts（文字叠加）→ 包含 TextStyle
          - 解析 audios（镜头级音频）→ 包含 AudioEffectInfo
       b. 解析 transitions（镜头间转场）
       c. 解析 audios（轨道级音频）
    3. 构建 VideoSynthesisData 根对象

    Args:
        d: 从 JSON 加载的字典

    Returns:
        VideoSynthesisData 对象
    """
    settings = VideoSynthesisSettings(**d.get("settings", {}))

    tracks = []
    for track_dict in d.get("tracks", []):
        shots = []
        for shot_dict in track_dict.get("shots", []):
            # 解析素材列表
            clips = [ClipInfo(**c) for c in shot_dict.get("clips", [])]

            # 解析文字叠加（包含样式）
            texts = []
            for text_dict in shot_dict.get("texts", []):
                style_payload = dict(text_dict.get("style", {}))
                # 兼容旧数据：移除废弃的 position 字段
                style_payload.pop("position", None)
                style = TextStyle(**style_payload)
                texts.append(TextInfo(
                    text=text_dict.get("text", ""),
                    start=text_dict.get("start", 0.0),
                    duration=text_dict.get("duration", 0.0),
                    style=style
                ))

            # 解析镜头级音频（包含效果）
            audios = []
            for audio_dict in shot_dict.get("audios", []):
                effect = AudioEffectInfo(**audio_dict.get("effect", {}))
                audios.append(AudioClipInfo(
                    input=audio_dict.get("input", ""),
                    media_type=audio_dict.get("media_type", "audio"),
                    start=audio_dict.get("start", 0.0),
                    duration=audio_dict.get("duration", 0.0),
                    effect=effect
                ))

            shots.append(ShotInfo(
                duration=shot_dict.get("duration", 0.0),
                clips=clips,
                texts=texts,
                audios=audios
            ))

        # 解析转场列表
        transitions = [TransitionInfo(**t) for t in track_dict.get("transitions", [])]

        # 解析轨道级音频
        track_audios = []
        for audio_dict in track_dict.get("audios", []):
            effect = AudioEffectInfo(**audio_dict.get("effect", {}))
            track_audios.append(AudioClipInfo(
                input=audio_dict.get("input", ""),
                media_type=audio_dict.get("media_type", "audio"),
                start=audio_dict.get("start", 0.0),
                duration=audio_dict.get("duration", 0.0),
                effect=effect
            ))

        tracks.append(TrackInfo(
            shots=shots,
            transitions=transitions,
            audios=track_audios
        ))

    return VideoSynthesisData(settings=settings, tracks=tracks)


@tool
def video_synthesis_tool(data: VideoSynthesisData) -> str:
    """MoviePy 视频合成工具（LangChain Tool 包装器）

    功能特性：
    - 多轨道（Track）多片段（Shot）多素材（Clip）的三层架构
    - 文字叠加（支持字体、颜色、描边、位置、自动缩放）
    - 简单转场（淡入淡出、交叉溶解、左右滑动）
    - 音频混合（轨道级和镜头级，支持淡入淡出效果）
    - 缩放动画（zoom_in, zoom_out）

    使用场景：
    - Agent 调用此工具生成视频
    - 接受 VideoSynthesisData 对象或兼容的 dict/JSON 字符串

    处理流程：
    1. 容错转换输入（dict/JSON → VideoSynthesisData）
    2. 创建临时任务目录：video_synthesis_task/{timestamp}_{uuid}/
    3. 保存配置为 video.json（便于调试）
    4. 调用 render_video() 渲染
    5. 返回输出路径或错误信息

    Args:
        data: VideoSynthesisData 对象，或兼容的 dict/JSON 字符串

    Returns:
        生成的视频文件路径，或错误信息

    Raises:
        TypeError: 输入类型不是 VideoSynthesisData/dict/JSON 字符串
    """
    # 容错转换：接受 dict 或 JSON 字符串
    if not isinstance(data, VideoSynthesisData):
        try:
            if isinstance(data, str):
                maybe = json.loads(data)
            elif isinstance(data, dict):
                maybe = data
            else:
                maybe = None
            if isinstance(maybe, dict):
                data = _dict_to_video_data(maybe)
        except Exception:
            raise TypeError("video_synthesis_tool expected VideoSynthesisData or compatible dict/JSON string")

    # 创建任务目录（时间戳 + UUID 确保唯一性）
    import time
    task_dir = f"video_synthesis_task/{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4()}"
    os.makedirs(task_dir, exist_ok=True)
    json_path = os.path.join(task_dir, "video.json")

    # 保存配置为 video.json
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(data.to_json(indent=2, ensure_ascii=False))

    # 调用渲染函数
    success, output_path, error_msg = render_video(json_path)

    if not success:
        return f"Video synthesis failed: {error_msg}"

    return output_path
