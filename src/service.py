import logging
import time

from src.AI.Agent import Agent
from src.preprocessing.Preprocessor import Preprocessor
import json
from src.AI.Retriever import FAISSRetriever_Tool
from src.AI.TTS import TTS
import requests
import re
import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)
def send_notification(message):
    requests.post("https://ntfy.sh/tanit",
                  data=message.encode(encoding='utf-8'))
class Service:
    def __init__(self):

        self.preprocessor=Preprocessor()
        self.reasoning_agent=Agent(system_prompt_file="assests/system_prompts/reasoning_sys_prompt.md")
        self.generic_agent=Agent(system_prompt_file="assests/system_prompts/generic_sys_prompt.md")
        self.router_agent=Agent(system_prompt_file="assests/system_prompts/router_sys_prompt.md")
        self.summarizer_TTS_agent=Agent(system_prompt_file="assests/system_prompts/summarizer_TTS_sys_prompt.md")
        self.guardrail_agent=Agent(system_prompt_file="assests/system_prompts/guardrails_sys_prompt.md")
        self.retriever=FAISSRetriever_Tool()
        self.tts=TTS()
        send_notification("Service initialized successfully.")

    def process(self,history:list,files_path:list,audio_path:str,text:str):
        message=[]
        audio_transcript=""
        t1=time.time()
        if files_path:
            t= time.time()
            pre=self.preprocessor.preprocess_docs(files_path)
            logger.info(f"Document preprocessing time: {time.time() - t} seconds")
            message.extend(pre)
        if audio_path:
            t=time.time()
            audio_transcript = self.preprocessor.preprocess_audio(audio_path)
            logger.info(f"Audio preprocessing time: {time.time() - t} seconds")
            message.append({"type":"text","text":f"Audio transcription: {audio_transcript}"})
        if text:
            message.append({"type":"text","text":text})
        
        history.append({"role":"user","content":message})
        #the next part can be implemented using langgraph or just a simple if else
        #for now i will implement it using a simple if else
        history_copy=history.copy()
        t=time.time()
        classification=self.router_agent.run(history_copy)
        logger.info(f"Classification time: {time.time() - t} seconds")
        # Clean up possible markdown wrapper
        cleaned_classification = re.sub(r'^```json\s*', '', classification.strip(), flags=re.IGNORECASE)
        cleaned_classification = re.sub(r'```$', '', cleaned_classification.strip())
        
        try:
            classification=json.loads(cleaned_classification)
        except json.JSONDecodeError as e:
            # Fallback to general agent behavior
            classification = {"is_reasoning_required": False, "retrieval_queries": []}
        llm_response=""
        if classification["is_reasoning_required"]:
            knowledge=[]
            for query in classification["retrieval_queries"]:
                knowledge.append(self.retriever.retrieve(query))
            history.append({"role":"user","content":[{"type":"text","text":f"knowledge: {knowledge}"}]})
            t=time.time()
            llm_response=self.reasoning_agent.run(history)
            logger.info(f"Reasoning agent processing time: {time.time() - t} seconds")
        else:
            t=time.time()
            llm_response=self.generic_agent.run(history)
            logger.info(f"Generic agent processing time: {time.time() - t} seconds")
        
        history.append({"role":"assistant","content":llm_response})
        if False: #manually changing it just for now . because we do not have a redy front interface
            #tts_script = self.summarizer_TTS_agent.run([{"role":"user","content":[{"type":"text","text":f" user_input: {text} and/or the audio transcript: {audio_transcript}\n, llm_output: {llm_response}"}]}])
            audio_out=self.tts.generate(llm_response)
            sf.write("audio_output.wav", audio_out[0], 24000)
        logger.info(f"Processing time: {time.time()-t1} seconds")
        return history

    def process_stream(self, history:list, files_path:list, audio_path:str, text:str):
        message=[]
        audio_transcript=""
        t1=time.time()

        if files_path:
            pre=self.preprocessor.preprocess_docs(files_path)
            message.extend(pre)
        if audio_path:
            audio_transcript = self.preprocessor.preprocess_audio(audio_path)
            message.append({"type":"text","text":f"Audio transcription: {audio_transcript}"})
        if text:
            message.append({"type":"text","text":text})

        history.append({"role":"user","content":message})
        history_copy=history.copy()
        classification=self.router_agent.run(history_copy)

        cleaned_classification = re.sub(r'^```json\s*', '', classification.strip(), flags=re.IGNORECASE)
        cleaned_classification = re.sub(r'```$', '', cleaned_classification.strip())

        try:
            classification=json.loads(cleaned_classification)
        except json.JSONDecodeError as e:
            classification = {"is_reasoning_required": False, "retrieval_queries": []}

        if classification["is_reasoning_required"]:
            knowledge=[]
            for query in classification["retrieval_queries"]:
                knowledge.append(self.retriever.retrieve(query))
            history.append({"role":"user","content":[{"type":"text","text":f"knowledge: {knowledge}"}]})
            agent = self.reasoning_agent
        else:
            agent = self.generic_agent
        llm_response=""
        first_token= False
        try:
            # Yield initial metadata so the UI can show transcription/extraction early
            yield {"type": "meta", "message": message, "audio_transcript": audio_transcript}
            for chunk in agent.run_stream(history):
                if not first_token:
                    first_token = True
                    logger.info(f"Time to first token: {time.time() - t1} seconds")
                llm_response+=chunk
                yield {"type": "chunk", "chunk": chunk}
        except Exception as e:
            logger.exception("Streaming failed, falling back to synchronous response")
            # On fallback, return a single chunk payload with the full response
            yield {"type": "chunk", "chunk": agent.run(history)}
        logger.info(f"Processing time: {time.time()-t1} seconds")
        if False: #manually changing it just for now . because we do not have a redy front interface
            tts_script = self.summarizer_TTS_agent.run([{"role":"user","content":[{"type":"text","text":f" user_input: {text} and/or the audio transcript: {audio_transcript}\n, llm_output: {llm_response}"}]}])
            audio_out=self.tts.generate(tts_script)
            sf.write("audio_output.wav", audio_out[0], 24000)
        
if __name__ == "__main__":
    service=Service()
    response=service.process(history=[],files_path=["/home/oussema/Downloads/Downloads/pdf_test/1.pdf"],audio_path=None,text="what sould be the next steps ?")
    print(response)

    
    with open("example.txt", "w", encoding="utf-8") as file:
        file.write(str(response))

    
    