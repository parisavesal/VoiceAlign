"""Provider adapters and measured, sequential speech pipeline."""
from __future__ import annotations
import os, re, shutil, subprocess, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol
import httpx
from dotenv import load_dotenv
from .reliability import RetryPolicy, post_with_retry
load_dotenv()

PROMPTS = {
    'baseline': 'You are a helpful assistant. Answer the user clearly and concisely for spoken playback.',
    'constraint_aware': ('You are a voice assistant. Identify and follow every explicit user constraint. '
        'Preserve names, numbers, units and exclusions. Do not invent missing information or claim to have performed actions. '
        'When information is missing, ask one focused clarification. Match the requested format and language; '
        'otherwise answer briefly in natural spoken prose. Output only the final answer.')
}
MAX_AUDIO = 10 * 1024 * 1024
AUDIO_TYPES = {'.wav':'audio/wav','.mp3':'audio/mpeg','.webm':'audio/webm','.ogg':'audio/ogg','.m4a':'audio/mp4','.mp4':'audio/mp4','.flac':'audio/flac'}

class ProviderError(RuntimeError): pass

@dataclass(frozen=True)
class Speech:
    data: bytes
    mime: str

@dataclass
class Result:
    transcript: str
    response: str
    stt_ms: float
    llm_ms: float
    tts_ms: float
    total_ms: float
    strategy: str
    mode: str
    models: dict
    input_tokens: int | None = None
    output_tokens: int | None = None
    def to_dict(self): return asdict(self)

class Provider(Protocol):
    mode: str
    models: dict
    def transcribe(self, audio: bytes, filename: str) -> str: ...
    def respond(self, transcript: str, strategy: str) -> tuple[str,int|None,int|None]: ...
    def speak(self, text: str) -> Speech: ...

def espeak(text: str, voice: str = 'en-us', speed: int = 155) -> Speech:
    binary = shutil.which('espeak-ng') or shutil.which('espeak')
    if not binary: raise ProviderError('Install eSpeak NG to use local speech synthesis; see README.')
    try:
        p = subprocess.run([binary, '--stdout', '-v', voice, '-s', str(speed), '--stdin'], input=text.encode(), capture_output=True, check=True, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ProviderError('Local speech synthesis failed.') from exc
    # eSpeak streaming WAV uses an unknown length sentinel. Repair header for browsers.
    b = bytearray(p.stdout)
    if b[:4] == b'RIFF' and b[36:40] == b'data':
        b[4:8] = (len(b)-8).to_bytes(4,'little'); b[40:44] = (len(b)-44).to_bytes(4,'little')
    if len(b) < 44: raise ProviderError('Empty synthesized audio.')
    return Speech(bytes(b),'audio/wav')

class LiveProvider:
    mode = 'live'
    def __init__(self, client: httpx.Client | None = None, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy or RetryPolicy()
        self.retry_events = []
        self.backend = os.getenv('VOICEALIGN_PROVIDER','openai').strip().lower()
        if self.backend not in {'openai','groq'}: raise ProviderError('VOICEALIGN_PROVIDER must be openai or groq.')
        key_name = 'GROQ_API_KEY' if self.backend == 'groq' else 'OPENAI_API_KEY'
        self.key = os.getenv(key_name,'').strip()
        if not self.key: raise ProviderError(f'Set {key_name} in .env to enable live AI.')
        self.eleven_key = os.getenv('ELEVENLABS_API_KEY','').strip()
        self.tts = os.getenv('VOICEALIGN_TTS','auto')
        if self.tts == 'auto': self.tts = 'elevenlabs' if self.eleven_key else 'local'
        if self.tts not in {'elevenlabs','local'}: raise ProviderError('VOICEALIGN_TTS must be auto, local or elevenlabs.')
        if self.tts == 'elevenlabs' and not self.eleven_key: raise ProviderError('Set ELEVENLABS_API_KEY for cloud TTS.')
        self.voice_id = os.getenv('ELEVENLABS_VOICE_ID','JBFqnCBsd6RMkjVDRZzb')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.voice_id): raise ProviderError('Invalid ElevenLabs voice ID.')
        self.models = {'stt':os.getenv('OPENAI_STT_MODEL','gpt-transcribe'), 'llm':os.getenv('OPENAI_LLM_MODEL','gpt-4.1-mini'), 'tts':os.getenv('ELEVENLABS_TTS_MODEL','eleven_flash_v2_5') if self.tts=='elevenlabs' else 'espeak-local', 'voice': self.voice_id if self.tts=='elevenlabs' else 'en-us'}
        if self.backend == 'groq':
            self.models.update(stt=os.getenv('GROQ_STT_MODEL','whisper-large-v3-turbo'), llm=os.getenv('GROQ_LLM_MODEL','openai/gpt-oss-20b'))
        self.models['provider'] = self.backend
        self.client = client or httpx.Client(timeout=httpx.Timeout(90,connect=10))
        self.owns_client = client is None
    def close(self):
        if self.owns_client: self.client.close()
    def _post(self, url, headers, **kwargs):
        try:
            return post_with_retry(self.client,url,headers,self.retry_policy,
                lambda info,delay: self.retry_events.append({**info,"wait_seconds":delay}),**kwargs)
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f'Provider request failed (HTTP {exc.response.status_code}). Check credentials, model access, quota or rate limits.') from exc
        except httpx.RequestError as exc:
            raise ProviderError('Provider connection failed or timed out.') from exc
    @property
    def auth(self): return {'Authorization':f'Bearer {self.key}'}
    def transcribe(self,audio,filename):
        suffix=Path(filename).suffix.lower()
        base = 'https://api.groq.com/openai/v1' if self.backend == 'groq' else 'https://api.openai.com/v1'
        r=self._post(base+'/audio/transcriptions',self.auth,data={'model':self.models['stt']},files={'file':('recording'+suffix,audio,AUDIO_TYPES[suffix])})
        return str(r.json().get('text','')).strip()
    def respond(self,transcript,strategy):
        if self.backend == 'groq':
            body = {'model':self.models['llm'], 'messages':[{'role':'system','content':PROMPTS[strategy]},{'role':'user','content':transcript}], 'max_completion_tokens':1024}
            if self.models['llm'].startswith('openai/gpt-oss-'): body['reasoning_effort']='low'
            r=self._post('https://api.groq.com/openai/v1/chat/completions',self.auth,json=body)
            j=r.json(); choices=j.get('choices') or []; choice=choices[0] if choices else {}
            text=(choice.get('message',{}).get('content') or '').strip()
            if choice.get('finish_reason')!='stop' or not text: raise ProviderError('LLM returned an incomplete or empty response.')
            u=j.get('usage') or {}; return text,u.get('prompt_tokens'),u.get('completion_tokens')
        r=self._post('https://api.openai.com/v1/responses',self.auth,json={'model':self.models['llm'],'instructions':PROMPTS[strategy],'input':transcript,'max_output_tokens':400,'store':False})
        j=r.json(); text='\n'.join(c['text'] for item in j.get('output',[]) if item.get('type')=='message' for c in item.get('content',[]) if c.get('type')=='output_text').strip()
        if j.get('status')!='completed' or not text: raise ProviderError('LLM returned an incomplete or empty response.')
        u=j.get('usage') or {}; return text,u.get('input_tokens'),u.get('output_tokens')
    def speak(self,text):
        if self.tts=='local': return espeak(text)
        r=self._post(f'https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}',{'xi-api-key':self.eleven_key,'Accept':'audio/mpeg'},params={'output_format':'mp3_44100_128'},json={'text':text,'model_id':self.models['tts']})
        if not r.content or not r.headers.get('content-type','').startswith('audio/'): raise ProviderError('TTS returned no valid audio.')
        return Speech(r.content,'audio/mpeg')

class ReplayProvider:
    """Explicit fixture replay; does NOT perform speech recognition or call an LLM."""
    mode='replay'
    models={'stt':'fixture','llm':'fixture','tts':'espeak-local','voice':'en-us'}
    def __init__(self, scenario: dict): self.scenario=scenario
    def transcribe(self,audio,filename): return self.scenario['prompt']
    def respond(self,transcript,strategy): return self.scenario['demo'][strategy],None,None
    def speak(self,text): return espeak(text)

def validate_audio(audio: bytes, filename: str):
    if not audio or len(audio)>MAX_AUDIO: raise ValueError('Audio must be nonempty and at most 10 MiB.')
    if Path(filename).suffix.lower() not in AUDIO_TYPES: raise ValueError('Unsupported audio format.')

def run_turn(provider: Provider, audio: bytes, filename: str, strategy: str) -> tuple[Result,Speech]:
    validate_audio(audio,filename)
    if strategy not in PROMPTS: raise ValueError('Unknown response strategy.')
    t0=time.perf_counter(); transcript=provider.transcribe(audio,filename); t1=time.perf_counter()
    if not transcript.strip(): raise ProviderError('No speech recognized. Try a clearer recording.')
    response,inp,out=provider.respond(transcript,strategy); t2=time.perf_counter()
    if not response.strip(): raise ProviderError('Empty assistant response.')
    speech=provider.speak(response); t3=time.perf_counter()
    ms=lambda t:round(t*1000,3)
    return Result(transcript,response,ms(t1-t0),ms(t2-t1),ms(t3-t2),ms(t3-t0),strategy,provider.mode,provider.models.copy(),inp,out),speech
