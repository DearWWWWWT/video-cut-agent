# Load environment variables from .env
from dotenv import load_dotenv
from pydantic import BaseModel
import os
load_dotenv()

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

# Tools
from tools.video_synthesis import video_synthesis_tool
from tools.media_generate.ark_base import seedance_lite_fflf2v, seedream_4_0_i2i
from sub_agents.media_analysis_agent import media_analysis_sub_agent_tool

class video_cut_result(BaseModel):
    video_path: str
    summary: str

system_prompt = """You are a professional video editing assistant. You will create edited videos based on user prompts and provided media assets (images, videos, audio).
Use the provided media assets appropriately according to user instructions. If you need to edit based on asset content, call the media analysis sub-agent tool to analyze and understand the materials.
Finally, call video_synthesis_tool to generate the required video output.
If the user provides modification suggestions or feedback, adjust the video editing plan accordingly and call video_synthesis_tool again to generate a new video.
Based on user needs, previous video results can also be used as video assets in new videos.
If the user does not provide any assets, analyze the user's prompt and use the i2i image generation tool to create the required image assets before proceeding with video editing.
"""
agent = create_agent(
    model=os.getenv("MODEL"),
    tools=[video_synthesis_tool, media_analysis_sub_agent_tool, seedream_4_0_i2i, seedance_lite_fflf2v],
    system_prompt=system_prompt,
    response_format=ToolStrategy(video_cut_result)
)
