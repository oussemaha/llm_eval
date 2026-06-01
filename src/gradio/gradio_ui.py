import logging
import gradio as gr

logger = logging.getLogger(__name__)

class MultimodalChatUI:
    def __init__(self, chat_callback):
        """
        chat_callback must now return:
        (chatbot_history, new_history, audio_output_path)
        """
        self.chat_callback = chat_callback
        self.demo = None

    def build(self):
        # ... (Theme and CSS remain the same as your snippet) ...
        theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="blue", neutral_hue="slate")
        
        custom_css = """
        .gradio-container { max-width: 1200px !important; margin: auto; }
        .header-title { text-align: center; font-size: 2.5rem !important; font-weight: 800 !important; background: linear-gradient(90deg, #4f46e5, #0ea5e9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem !important; }
        .header-subtitle { text-align: center; color: var(--neutral-500); font-size: 1.1rem; margin-bottom: 2rem !important; }
        .chat-panel { border-radius: 12px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
        """

        self.theme = theme
        self.custom_css = custom_css

        with gr.Blocks(title="TanitAI Assistant") as demo:
            gr.Markdown("# ✨ TanitAI Assistant", elem_classes=["header-title"])
            gr.Markdown("An intelligent multimodal assistant.", elem_classes=["header-subtitle"])

            history_state = gr.State([])

            with gr.Row():
                # Chat Interface Column
                with gr.Column(scale=7, elem_classes=["chat-panel"]):
                    chatbot = gr.Chatbot(height=600, show_label=False)

                    with gr.Row(equal_height=True):
                        text_input = gr.Textbox(
                            placeholder="Type a message...",
                            show_label=False,
                            container=False,
                            scale=8,
                            autofocus=True,
                        )
                        send_btn = gr.Button("📤 Send", variant="primary", scale=1)

                # Tools & Uploads Column
                with gr.Column(scale=3):
                    gr.Markdown("### 🔊 Assistant Voice")
                    # Added the output audio component here
                    audio_output = gr.Audio(
                        label="Response Audio",
                        interactive=False,
                        autoplay=True, # Automatically plays when the model responds
                        type="filepath"
                    )

                    gr.Markdown("### 🧰 Modalities")
                    with gr.Accordion("🎙️ Voice Input", open=True):
                        audio_input = gr.Audio(sources=["microphone"], type="filepath", show_label=False)

                    with gr.Accordion("📎 Attachments", open=True):
                        file_input = gr.File(file_count="multiple", show_label=False)

                    gr.Markdown("### ⚙️ Actions")
                    clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

            # --- Interactions ---
            
            # Helper to handle the trigger
            # Note: outputs now include [chatbot, history_state, audio_output]
            chat_inputs = [text_input, audio_input, file_input, history_state]
            chat_outputs = [chatbot, history_state, audio_output]

            text_input.submit(
                fn=self.chat_callback,
                inputs=chat_inputs,
                outputs=chat_outputs,
            ).then(
                fn=lambda: ("", None, None),
                inputs=None,
                outputs=[text_input, audio_input, file_input],
            )

            send_btn.click(
                fn=self.chat_callback,
                inputs=chat_inputs,
                outputs=chat_outputs,
            ).then(
                fn=lambda: ("", None, None),
                inputs=None,
                outputs=[text_input, audio_input, file_input],
            )

            clear_btn.click(
                fn=lambda: ([], [], None, "", None, None),
                inputs=None,
                outputs=[chatbot, history_state, audio_output, text_input, audio_input, file_input],
            )

        self.demo = demo
        demo.queue()
        return demo

    def launch(self, **kwargs):
        if self.demo is None: self.build()
        if "theme" not in kwargs: kwargs["theme"] = self.theme
        if "css" not in kwargs: kwargs["css"] = self.custom_css
        self.demo.launch(**kwargs)