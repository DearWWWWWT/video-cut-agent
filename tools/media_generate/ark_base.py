import os
from PIL import Image
from dotenv import load_dotenv
from volcenginesdkarkruntime import Ark
import base64
from io import BytesIO
import time
import uuid
import requests
import logging
from langchain.tools import tool

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

"""Media generation via Ark models (Seedance / Seedream).

All generated file paths are normalized to absolute paths for easier downstream usage
and to avoid ambiguity when the working directory changes. The base task directory
is placed under the current project's root (cwd) at response_data/ark.
"""
TASK_DIR = os.path.abspath(os.path.join(os.getcwd(), "response_data", "ark"))

client = Ark(api_key=os.environ.get("ARK_API_KEY"))


def _image2base64(image: str | Image.Image) -> str:
    if isinstance(image, str):
        with open(image, "rb") as image_file:
            img = Image.open(image_file)
            img = img.convert("RGB")
            buffer = BytesIO()
            img.save(buffer, format="JPEG")
            image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    elif isinstance(image, Image.Image):
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    else:
        raise ValueError("image must be a file path or a PIL.Image.Image")
    return image_base64


@tool
def seedance_pro_fflf2v(prompt: str,
                         first_image: str | Image.Image,
                         last_image: str | Image.Image | None = None,
                         resolution: str = "720p",
                         ratio: str = "keep_ratio",
                         duration: int = 5,
                         fps: int = 16,
                         watermark: bool = False,
                         seed: int = -1,
                         camerafixed: bool = False,
                         output_folder: str | None = None,
                         ):
    """Generate video using doubao-seedance-1-0-pro image-to-video model.

    Args:
        prompt: Text prompt for video generation (Chinese or English, max 300 Chinese chars or 600 English words).
        first_image: First frame image (file path or PIL Image) used to start motion.
        last_image: Optional last frame image (file path or PIL Image) to guide ending state.
        resolution: Output video resolution (e.g. 480p, 720p, 1080p).
        ratio: Aspect ratio handling method, typically 'keep_ratio'.
        duration: Video duration in seconds (API capped, typically <= 10).
        fps: Frames per second (API capped, e.g. <= 30).
        watermark: Whether to add a watermark.
        seed: Random seed (-1 for stochastic / random).
        camerafixed: Whether to fix camera movement.
        output_folder: Optional folder to store result; if omitted auto directory under response_data/ark.

    Returns:
        Path to generated MP4 file or None if failed.
    """
    # api reference: https://www.volcengine.com/docs/82379/1520757
    config_str = f"--rs {resolution} --rt {ratio} --dur {duration} --fps {fps} --wm {str(watermark).lower()} --sd {seed}"
    if watermark:
        config_str += f" --wm true"
    if seed >= 0:
        config_str += f" --sd {seed}"
    if camerafixed:
        config_str += f" --cf true"

    first_image_url = f"data:image/jpeg;base64,{_image2base64(first_image)}"

    content = [
        {
            "type": "text",
            "text": f"{prompt} {config_str}"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": first_image_url
            },
            "role": "first_frame"
        }
    ]
    if last_image is not None:
        last_image_url = f"data:image/jpeg;base64,{_image2base64(last_image)}"
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": last_image_url
                },
                "role": "last_frame"
            }
        )
    try:
        # Normalize optional output folder to absolute
        if output_folder is not None:
            output_folder = os.path.abspath(output_folder)
        os.makedirs(TASK_DIR, exist_ok=True)
        resp = client.content_generation.tasks.create(
            model="doubao-seedance-1-0-pro-250528",
            content=content,
        )
    except Exception as e:
        logger.error(f"Error creating task: {e}")
        return None

    logger.info(f"ark seedance pro i2v task created with ID: {resp.id}")
    task_id = resp.id

    count = 0
    while count < 3600: # Timeout after 30 minutes
        resp = client.content_generation.tasks.get(
            task_id=task_id,
        )
        logger.debug(resp)
        if resp.status == "succeeded":
            video_url = resp.content.video_url
            video_data = requests.get(video_url).content

            if output_folder is not None:
                os.makedirs(output_folder, exist_ok=True)
                output_path = os.path.abspath(os.path.join(output_folder, f"{time.strftime('%Y%m%d%H%M%S')}_gen.mp4"))
            else:
                task_dir = os.path.abspath(os.path.join(TASK_DIR, f"{time.strftime('%Y%m%d%H%M%S')}_seedance_pro_fflf2v"))
                os.makedirs(task_dir, exist_ok=False)
                output_path = os.path.abspath(os.path.join(task_dir, f"{time.strftime('%Y%m%d%H%M%S')}_gen.mp4"))

            with open(output_path, "wb") as video_file:
                video_file.write(video_data)

            logger.info(f"success generating video from seedance-pro, saved to {output_path}")
            return output_path

        elif resp.status == "failed":
            logger.error("Task failed.")
            break
        else:
            logger.debug("Task is still in progress. Retrying in 1 second...")
            time.sleep(1)
        count += 1

    if count == 3600:
        logger.error("Task timed out.")

    return None


@tool
def seedance_lite_fflf2v(prompt: str,
                         first_image: str | Image.Image,
                         last_image: str | Image.Image | None = None,
                         resolution: str = "720p",
                         ratio: str = "keep_ratio",
                         duration: int = 5,
                         fps: int = 16,
                         watermark: bool = False,
                         seed: int = -1,
                         camerafixed: bool = False,
                         output_folder: str | None = None,
                         ):
    """
    Generate video using doubao-seedance-1-0-lite image-to-video model
    Args:
        prompt: Text prompt for video generation (Chinese or English, max 300 Chinese chars or 600 English words)
        first_image: First frame image (file path or PIL Image)
        last_image: Last frame image (file path or PIL Image), optional
        resolution: Output video resolution, e.g. 480p, 720p, 1080p
        ratio: Aspect ratio handling method, "keep_ratio" or "stretch"
        duration: Video duration in seconds (max 10 seconds)
        fps: Frames per second (max 30)
        watermark: Whether to add watermark
        seed: Random seed for controlling randomness (-1 for random)
        camerafixed: Whether to use fixed camera mode
        output_folder: Output folder path
    """



    # api reference: https://www.volcengine.com/docs/82379/1520757
    config_str = f"--rs {resolution} --rt {ratio} --dur {duration} --fps {fps} --wm {str(watermark).lower()} --sd {seed}"
    if watermark:
        config_str += f" --wm true"
    if seed >= 0:
        config_str += f" --sd {seed}"
    if camerafixed:
        config_str += f" --cf true"

    first_image_url = f"data:image/jpeg;base64,{_image2base64(first_image)}"

    content = [
        {
            "type": "text",
            "text": f"{prompt} {config_str}"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": first_image_url
            },
            "role": "first_frame"
        }
    ]
    if last_image is not None:
        last_image_url = f"data:image/jpeg;base64,{_image2base64(last_image)}"
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": last_image_url
                },
                "role": "last_frame"
            }
        )
    try:
        if output_folder is not None:
            output_folder = os.path.abspath(output_folder)
        os.makedirs(TASK_DIR, exist_ok=True)
        resp = client.content_generation.tasks.create(
            model="doubao-seedance-1-0-lite-i2v-250428",
            content=content,
        )
    except Exception as e:
        logger.error(f"Error creating task: {e}")
        return None

    logger.info(f"ark seedance lite i2v task created with ID: {resp.id}")
    task_id = resp.id

    count = 0
    while count < 3600: # Timeout after 30 minutes
        resp = client.content_generation.tasks.get(
            task_id=task_id,
        )
        logger.debug(resp)
        if resp.status == "succeeded":
            video_url = resp.content.video_url
            video_data = requests.get(video_url).content

            if output_folder is not None:
                os.makedirs(output_folder, exist_ok=True)
                output_path = os.path.abspath(os.path.join(output_folder, f"{time.strftime('%Y%m%d%H%M%S')}_gen.mp4"))
            else:
                task_dir = os.path.abspath(os.path.join(TASK_DIR, f"{time.strftime('%Y%m%d%H%M%S')}_seedance_lite_fflf2v"))
                os.makedirs(task_dir, exist_ok=False)
                output_path = os.path.abspath(os.path.join(task_dir, f"{time.strftime('%Y%m%d%H%M%S')}_gen.mp4"))

            with open(output_path, "wb") as video_file:
                video_file.write(video_data)

            logger.info(f"success generating video from seedance-lite, saved to {output_path}")
            return output_path

        elif resp.status == "failed":
            logger.error("Task failed.")
            break
        else:
            logger.debug("Task is still in progress. Retrying in 1 second...")
            time.sleep(1)
        count += 1

    if count == 3600:
        logger.error("Task timed out.")

    return None


@tool
def seedream_4_0_i2i(prompt: str,
                     images: str | Image.Image | list[str] | list[Image.Image] | list[str | Image.Image] | None,
                     size: str = "2K",
                     seed: int = -1,
                     sequential_image_generation: str = "disabled",
                     sequential_image_generation_options: dict | None = None,
                     response_format: str = "url",
                     watermark: bool = False,
                     save_folder: str | None = None,
                     ):
    """
    Generate image using doubao-seedream-4.0 image-to-image model

    Args:
        prompt: Text prompt for image generation (Chinese or English, max 300 Chinese chars or 600 English words)
        images: Input image(s) - single image (file path or PIL Image) or list of images (max 10 images) or no image(text to image)
        size: Output image size, 1K, 2K, 4K or 2048x2048, 2304x1728, 1728x2304, 2560x1440, 1440x2560, 2496x1664, 1664x2496, 3024x1296
        seed: Random seed for controlling randomness (-1 for random)
        sequential_image_generation: Control sequential image generation ("auto" or "disabled")
        sequential_image_generation_options: Options for sequential generation (when set to "auto")
        response_format: Return format ("url" or "b64_json")
        watermark: Whether to add watermark
        output_folder: Output folder path

    Returns:
        str: Path to saved image or None if failed
    """
    return seedream_i2i(model="doubao-seedream-4-0-250828",
                        prompt=prompt,
                        images=images,
                        size=size,
                        seed=seed,
                        sequential_image_generation=sequential_image_generation,
                        sequential_image_generation_options=sequential_image_generation_options,
                        response_format=response_format,
                        watermark=watermark,
                        optimize_prompt=True,
                        save_folder=save_folder,
                        )


@tool
def seedream_3_0_i2i(prompt: str,
                    image: str | None,
                    size: str = "2K",
                    seed: int = -1,
                    response_format: str = "url",
                    watermark: bool = False,
                    save_folder: str | None = None,
                    ):
    """Generate single image using doubao-seededit-3.0 (image-to-image or pure text-to-image).

    Args:
        prompt: Text prompt (Chinese or English, length per API limits).
        image: Optional reference image path; if None does pure prompt generation.
        size: Target output size string (e.g. '2K').
        seed: Random seed (-1 for random).
        response_format: 'url' (download from URL) or 'b64_json'.
        watermark: Whether to include watermark.
        save_folder: Optional folder to save result; auto-created if omitted.

    Returns:
        Path to saved image (.jpg) or None if generation failed.
    """
    return seedream_i2i(model="doubao-seededit-3-0-i2i-250628",
                        prompt=prompt,
                        images=image,
                        size=size,
                        seed=seed,
                        sequential_image_generation=None,
                        sequential_image_generation_options=None,
                        response_format=response_format,
                        watermark=watermark,
                        optimize_prompt=None,
                        save_folder=save_folder,
                        )


def seedream_i2i(model: str,
                prompt: str,
                images: str | Image.Image | list[str] | list[Image.Image] | list[str | Image.Image] | None,
                size: str = "2K",
                seed: int = -1,
                sequential_image_generation: str | None = None,
                sequential_image_generation_options: dict | None = None,
                response_format: str = "url",
                watermark: bool = False,
                optimize_prompt: bool | None  = None,
                save_folder: str | None = None,
                ):
    """
    Args:
        model: Model name, e.g. "doubao-seedream-4-0-250828"
        prompt: Text prompt for image generation (Chinese or English, max 300 Chinese chars or 600 English words)
        images: Input image(s) - single image (file path or PIL Image) or list of images (max 10 images)
        size: Output image size, 1K, 2K, 4K or 2048x2048, 2304x1728, 1728x2304, 2560x1440, 1440x2560, 2496x1664, 1664x2496, 3024x1296
        seed: Random seed for controlling randomness (-1 for random)
        sequential_image_generation: Control sequential image generation ("auto" or "disabled")
        sequential_image_generation_options: Options for sequential generation (when set to "auto")
        response_format: Return format ("url" or "b64_json")
        watermark: Whether to add watermark
        optimize_prompt: Whether to optimize the prompt
        output_folder: Output folder path

    Returns:
        str: Path to saved image or None if failed
    """

    images_str: list[str] = []
    # Convert image(s) to base64 format
    if isinstance(images, list):
        # Multiple images (max 10 according to documentation)
        if len(images) > 10:
            raise ValueError("Maximum 10 images are supported")

        image_list = []
        for img in images:
            if isinstance(img, str) or isinstance(img, Image.Image):
                img_base64 = f"data:image/jpeg;base64,{_image2base64(img)}"
                image_list.append(img_base64)
            else:
                raise ValueError("Each image must be a file path or a PIL.Image.Image")

        # For multiple images, pass as array
        if len(image_list) > 0:
            images_str = image_list
    elif isinstance(images, str) or isinstance(images, Image.Image):
        image_data = f"data:image/jpeg;base64,{_image2base64(images)}"
        images_str = [image_data]
    else:
        if images:
            raise ValueError("image must be a file path or a PIL.Image.Image")    # Prepare the extra_body parameters (excluding prompt which is a direct parameter)

    extra = {}
    # Add optional parameters
    if seed != -1:
        extra["seed"] = seed

    if sequential_image_generation_options is not None and sequential_image_generation == "auto":
        extra["sequential_image_generation_options"] = sequential_image_generation_options

    try:
        # Use images.generate for image generation
        resp = client.images.generate(
            model=model,
            prompt=prompt,
            image=images_str,
            response_format=response_format,
            size=size,
            watermark=watermark,
            sequential_image_generation=sequential_image_generation,
            optimize_prompt=optimize_prompt,
            **extra
        )

        logger.info(f"Image generation completed successfully")

        id = uuid.uuid4().hex[:8]
        time_str = time.strftime('%Y%m%d%H%M%S')
        if save_folder is None:
            save_folder = os.path.abspath(os.path.join(TASK_DIR, f"{time_str}_{id}_seedream_4_0_i2i"))
        else:
            save_folder = os.path.abspath(save_folder)
        os.makedirs(save_folder, exist_ok=True)
        output_path = os.path.abspath(os.path.join(save_folder, f"{time_str}_{id}_seedream_i2i.jpg"))
        info_path = os.path.abspath(os.path.join(save_folder, f"{time_str}_{id}_info.txt"))
        with open(info_path, "w", encoding="utf-8") as info_file:
            info_file.write(f"Prompt: {prompt}\n")
            info_file.write(f"Model: doubao-seedream-4-0-250828\n")
            info_file.write(f"Size: {size}\n")
            info_file.write(f"Seed: {seed}\n")
            info_file.write(f"Sequential Image Generation: {sequential_image_generation}\n")
            if sequential_image_generation_options is not None and sequential_image_generation == "auto":
                info_file.write(f"Sequential Image Generation Options: {sequential_image_generation_options}\n")
            # Write detailed images info without base64 content
            if isinstance(images, list):
                info_file.write(f"Images Count: {len(images)}\n")
                for i, img in enumerate(images):
                    if isinstance(img, str):
                        info_file.write(f"Image {i+1}: File path - {img}\n")
                    elif isinstance(img, Image.Image):
                        info_file.write(f"Image {i+1}: PIL Image - Size: {img.size if hasattr(img, 'size') else 'Unknown'}, Mode: {img.mode if hasattr(img, 'mode') else 'Unknown'}\n")
                    else:
                        info_file.write(f"Image {i+1}: Unknown type - {type(img)}\n")
            elif isinstance(images, str):
                info_file.write(f"Images: File path - {images}\n")
            elif isinstance(images, Image.Image):
                info_file.write(f"Images: PIL Image - Size: {images.size if hasattr(images, 'size') else 'Unknown'}, Mode: {images.mode if hasattr(images, 'mode') else 'Unknown'}\n")
            else:
                info_file.write("Images: None\n")

        if response_format == "url":
            if hasattr(resp, 'data') and len(resp.data) > 0:
                image_url = resp.data[0].url

                # Download the image
                image_data = requests.get(image_url).content

                with open(output_path, "wb") as image_file:
                    image_file.write(image_data)

                logger.info(f"Image saved to {output_path}")
                return output_path

        elif response_format == "b64_json":
            if hasattr(resp, 'data') and len(resp.data) > 0:
                image_b64 = resp.data[0].b64_json
                image_data = base64.b64decode(image_b64)

                with open(output_path, "wb") as image_file:
                    image_file.write(image_data)

                logger.info(f"Image saved to {output_path}")
                return output_path

    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return None

    logger.error("No image data received")
    return None
