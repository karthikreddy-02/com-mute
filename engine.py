import whisper
from pyannote.audio import Pipeline
import torch
from pydub import AudioSegment
import librosa
import os

class AudioEngine:
    def __init__(self, hf_token):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f'Initializing device on {self.device}')

        # Load models once and keep them in memory
        self.stt_model = whisper.load_model('base')
        
        # Note: We use use_auth_token as it's more compatible with older pyannote installs
        self.diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        ).to(self.device)

    def _to_wav(self, filepath):
        if filepath.lower().endswith(".wav"):
            return filepath
        audio = AudioSegment.from_file(filepath)
        audio = audio.set_frame_rate(16000).set_channels(1)
        wav_path = os.path.splitext(filepath)[0] + ".wav"
        audio.export(wav_path, format="wav")
        return wav_path

    def process(self, filepath):
        print(f"--- Starting Analysis for {os.path.basename(filepath)} ---")

        # 0. Normalize to 16kHz mono WAV.
        # The extension sends webm/opus; pyannote loads audio via torchaudio's
        # soundfile backend, which cannot decode webm. Convert up front so both
        # Whisper and pyannote read a format they support.
        wav_path = self._to_wav(filepath)

        try:
            # 1. Transcribe (Whisper)
            print("Transcribing...")
            result = self.stt_model.transcribe(wav_path)
            segments = result.get("segments", [])

            # 2. Get duration (Librosa)
            # This is the "insurance policy" against the Python 3.13 Telemetry bug
            print("Calculating metadata...")
            duration = librosa.get_duration(path=wav_path)

            # 3. Diarize (Pyannote)
            # We pass the dictionary to FORCE the duration value into the internal metrics
            print("Diarizing speakers...")
            diarization = self.diarization_pipeline({
                "audio": wav_path,
                "duration": duration
            })
        finally:
            if wav_path != filepath and os.path.exists(wav_path):
                os.remove(wav_path)

        # 4. Merge Data
        print("Merging text and speaker labels...")
        merged = []
        for segment in segments:
            mid = (segment['start'] + segment['end']) / 2
            speaker = 'UNKNOWN'

            for turn, _, current_speaker in diarization.itertracks(yield_label=True):
                if turn.start <= mid <= turn.end:
                    speaker = current_speaker
                    break
                    
            merged.append({
                "start": segment['start'], 
                "end": segment['end'], 
                "text": segment['text'], 
                "speaker": speaker
            })
        
        print(f"Analysis complete. Found {len(merged)} segments.")
        return merged
    
    def create_muted_file(self, filepath, target_speaker, merged_data):
        print(f"Muting {target_speaker} in {filepath}...")
        audio = AudioSegment.from_file(filepath)

        # We must assign the result back to the 'audio' variable
        for data in merged_data:
            if data['speaker'] == target_speaker:
                start_ms = int(data['start'] * 1000)
                end_ms = int(data['end'] * 1000)
                
                # Slicing the audio and inserting silence
                silence = AudioSegment.silent(duration=end_ms - start_ms)
                audio = audio[:start_ms] + silence + audio[end_ms:]
        
        out_path = f'muted_{target_speaker}.mp3'
        audio.export(out_path, format='mp3')
        print(f"Muted file saved to: {out_path}")
        return out_path