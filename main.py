import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)
##PoC with gradio or streamlit
from src.service import Service
from src.gradio.gradio_ui import MultimodalChatUI


svc = Service()


def chat_logic(message, audio, files, history):
    """Streaming generator callback for Gradio chat interface."""
    history = history or []
    audio_output_path = "/root/llm_eval/audio_output.wav"
    
    # Add user message to history
    history.append({"role": "user", "content": message})
    
    # Add empty assistant message to be filled with streaming response
    history.append({"role": "assistant", "content": ""})
    
    def build_ui(chat_history):
        ui_history = []
        for msg in chat_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            text_parts.append(item.get("text", ""))
                        elif item.get("type") == "image_url":
                            text_parts.append("[Image attached]")
                ui_history.append({"role": role, "content": "\\n".join(text_parts)})
            else:
                ui_history.append({"role": role, "content": str(content)})
        return ui_history

    # Stream the response and yield updates for each chunk
    for chunk in svc.process_stream(
        history=history[:-2],  # Pass history without the empty assistant message
        text=message,
        audio_path=audio,
        files_path=files,
    ):
        # Handle metadata or chunk payloads from the streaming service
        if isinstance(chunk, dict) and chunk.get("type") == "meta":
            # Replace the user's last message content with the preprocessed message list
            if len(history) >= 2 and history[-2].get("role") == "user":
                history[-2]["content"] = chunk.get("message", history[-2]["content"])
            else:
                history.append({"role": "user", "content": chunk.get("message")})
            # audio_transcript is available in chunk.get("audio_transcript") if needed
            yield build_ui(history), history, None
        elif isinstance(chunk, dict) and chunk.get("type") == "chunk":
            history[-1]["content"] += chunk.get("chunk", "")
            yield build_ui(history), history, None
        else:
            # Fallback for older service behavior returning plain strings
            history[-1]["content"] += str(chunk)
            yield build_ui(history), history, None

    # After streaming finishes, return the completed audio file path
    yield build_ui(history), history, audio_output_path

if __name__ == "__main__":
    ui = MultimodalChatUI(chat_callback=chat_logic)

    demo = ui.build()
    demo.launch(server_name="127.0.0.1", share=True)
