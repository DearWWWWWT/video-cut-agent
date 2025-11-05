# 图片分析工具
import json
import os
from PIL import Image
from PIL.ExifTags import TAGS
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage


@tool
def image_basic_analysis_tool(image_path: str) -> str:
    """
    分析图片文件，返回图片的基础信息

    Args:
        image_path: 图片文件的路径

    Returns:
        包含图片信息的JSON字符串
    """
    try:
        if not os.path.exists(image_path):
            return json.dumps({"error": f"文件不存在: {image_path}"}, ensure_ascii=False)

        # 打开图片
        with Image.open(image_path) as img:
            # 基础信息
            info = {
                "file_path": image_path,
                "file_name": os.path.basename(image_path),
                "file_size_bytes": os.path.getsize(image_path),
                "file_size_mb": round(os.path.getsize(image_path) / (1024 * 1024), 2),
                "image_format": img.format,
                "image_mode": img.mode,
                "dimensions": {
                    "width": img.width,
                    "height": img.height,
                    "aspect_ratio": round(img.width / img.height, 2)
                },
                "color_info": {
                    "has_transparency": img.mode in ('RGBA', 'LA', 'P'),
                    "color_channels": len(img.getbands()) if hasattr(img, 'getbands') else None
                }
            }

            # 获取EXIF信息（如果有）
            exif_data = {}
            if hasattr(img, '_getexif') and img._getexif() is not None:
                exif = img._getexif()
                for tag_id, value in exif.items():
                    tag_name = TAGS.get(tag_id, tag_id)
                    exif_data[tag_name] = str(value)

            info["exif_data"] = exif_data

            # 分析颜色信息
            try:
                # 获取主要颜色（简化版本）
                img_rgb = img.convert('RGB')
                colors = img_rgb.getcolors(maxcolors=256*256*256)
                if colors:
                    # 获取最常见的颜色
                    dominant_color = max(colors, key=lambda item: item[0])
                    info["color_info"]["dominant_color_rgb"] = dominant_color[1]
            except:
                pass

            return json.dumps(info, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"error": f"图片分析失败: {str(e)}"}, ensure_ascii=False)


@tool
def image_understand_tool(image_path: str) -> str:
    """
    理解图片内容，返回图片的描述信息

    Args:
        image_path: 图片文件的路径

    Returns:
        包含图片描述信息的字符串
    """
    try:
        with Image.open(image_path) as img:
            base64_str = ""
            import io
            import base64
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG")
            base64_str = base64.b64encode(buffered.getvalue()).decode()

        llm = init_chat_model(model=os.getenv("MODEL"))

        system_message = SystemMessage(content="You are an image understanding assistant.")
        human_message = HumanMessage(content=[
            {
                "type": "image",
                "base64": base64_str,
                "mime_type": "image/jpeg",
            }
        ])

        rsps = llm.invoke(
            [
                system_message,
                human_message
            ]
        )

        return rsps.content

    except Exception as e:
        return f"图片理解失败: {str(e)}"
