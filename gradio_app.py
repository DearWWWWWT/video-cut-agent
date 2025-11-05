# Gradio Web 应用 - Video-Cut-Agent
# 作者：WenTao

import gradio as gr
import time
from pathlib import Path
from agent import agent


def process_request(prompt: str, files=None, history=None):
    """多轮对话的流式处理函数。

    输出顺序: markdown, video, prompt_value, files_value, history_state
    """
    history = history or []
    if not prompt.strip():
        yield "请输入视频制作需求！", None, prompt, files, history
        return

    def _normalize_paths(file_paths):
        normed = []
        for p in file_paths or []:
            try:
                normed.append(Path(p).expanduser().resolve().as_posix())
            except Exception:
                normed.append(str(p))
        return normed

    normalized_files = _normalize_paths(files) if files else []
    user_content = f"user prompt:{prompt}"
    if normalized_files:
        user_content += (
            "\nuse these files as base materials for video creation.\nmaterial list:\n" +
            "```files\n" + "\n".join(normalized_files) + "\n```\n"
        )

    working_history = history + [{"role": "user", "content": user_content}]

    def render_history(hist):
        out = []
        for i, m in enumerate(hist):
            role_label = "用户" if m["role"] == "user" else "助手"
            out.append(f"### {role_label} {i+1}\n\n{m['content']}\n")
        return "\n".join(out)

    md = "# 💬 对话历史\n\n" + render_history(working_history) + "\n# 🚀 执行步骤\n\n"
    yield md, None, prompt, files, working_history

    lc_messages = [{"role": m["role"], "content": m["content"]} for m in working_history]
    step_counter = 0
    last_data = {}

    try:
        for chunk in agent.stream({"messages": lc_messages}, stream_mode="updates"):
            for step, data in chunk.items():
                last_data = data
                step_counter += 1
                md += f"## 📋 Step {step_counter}: {step.upper()}\n\n"
                messages = data.get("messages", [])
                if messages:
                    last_msg = messages[-1]
                    blocks = getattr(last_msg, "content_blocks", [])
                    for b in blocks:
                        if b.get("type") == "text":
                            md += f"> {b['text']}\n\n"
                        elif b.get("type") == "tool_call":
                            md += f"> 🔧 调用工具: {b.get('name','未知')}\n\n"
                md += "---\n\n"
                yield md, None, prompt, files, working_history

        structured = last_data.get("structured_response", None)
        video_path = getattr(structured, "video_path", None) if structured else None
        assistant_summary = "生成完成" + (f", 视频路径: {video_path}" if video_path else " (无视频输出)")
        final_history = working_history + [{"role": "assistant", "content": assistant_summary}]
        md += f"## ✅ 完成\n\n{assistant_summary}\n\n**结束时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        yield md, video_path, "", None, final_history
    except Exception as e:
        err = f"发生错误: {e}"
        final_history = working_history + [{"role": "assistant", "content": err}]
        md += f"## ❌ 错误\n\n{err}\n"
        yield md, None, "", None, final_history


def create_app():
    with gr.Blocks(title="Video-Cut-Agent", theme=gr.themes.Soft()) as app:
        gr.HTML(
            """
        <div style="text-align: center; padding: 20px; background: linear-gradient(90deg,#667eea 0%,#764ba2 100%); border-radius: 10px; margin-bottom: 20px;">
            <h1 style="color: white; margin: 0;">🎬 Video-Cut-Agent</h1>
            <p style="color: white; margin: 5px 0 0 0;"><strong>作者：WenTao</strong></p>
            <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">视频剪辑智能助手</p>
        </div>
        """
        )
        with gr.Row():
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(
                    label="📝 视频制作需求",
                    placeholder="例如：创建一个5秒的视频，背景色每秒切换红/蓝/绿，24fps，1080x1920",
                    lines=4,
                )
                files_input = gr.File(
                    label="📎 上传素材（可选）",
                    file_count="multiple",
                    type="filepath",
                    file_types=["image", "video", "audio"],
                )
                submit_btn = gr.Button("🚀 开始制作", variant="primary")
                gr.HTML("<h4>💡 示例</h4>")
                example1_btn = gr.Button("彩色背景切换", size="sm")
                example2_btn = gr.Button("渐变效果", size="sm")
            with gr.Column(scale=2):
                output_display = gr.Markdown(height=600)
            with gr.Column(scale=2):
                output_video = gr.Video(label="🎥 输出视频", height=600)

        history_state = gr.State([])

        submit_btn.click(
            fn=process_request,
            inputs=[prompt_input, files_input, history_state],
            outputs=[output_display, output_video, prompt_input, files_input, history_state],
            show_progress=True,
        )
        example1_btn.click(
            fn=lambda: "创建一个5秒的视频，背景色每秒在红、蓝、绿之间切换，24fps，1080x1920分辨率",
            outputs=[prompt_input],
        )
        example2_btn.click(
            fn=lambda: "制作一个从黑色渐变到白色的3秒视频，1920x1080分辨率",
            outputs=[prompt_input],
        )
        return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
