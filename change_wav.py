import os
import numpy as np
import pandas as pd
import soundfile as sf
import re

# -------------------- 설정 --------------------
data_dir = "data"                                # 최상위 데이터 폴더
raw_dir = os.path.join(data_dir, "KsponSpeech_0001")  # PCM + TXT 파일 위치
audio_dir = os.path.join(data_dir, "audio")      # WAV 변환 파일 저장 폴더
os.makedirs(audio_dir, exist_ok=True)

sample_rate = 16000  # PCM 샘플링 속도
dtype = np.int16     # PCM 비트 깊이
# ---------------------------------------------
# 텍스트 정규화 함수 
def normalize_text(text:str) -> str:
    # b/, n/, o/ 같은 표식 제거
    text = re.sub(r"[a-zA-Z]+/", "", text)
    # 괄호 안 내용 제거
    text = re.sub(r"\([^)]*\)", "", text)
    # 특수 문자 제거 
    text = re.sub(r"[^ㄱ-ㅎ가-힣a-z0-9 ]", "", text)
    # 여러 공백 하나로 치환하기
    text = re.sub(r"\s+", " ", text).strip()
    
    return text 
# DataFrame 생성용 리스트
records = []

# PCM 파일 탐색
for file in os.listdir(raw_dir):
    if file.endswith(".pcm"):
        pcm_path = os.path.join(raw_dir, file)
        wav_filename = file.replace(".pcm", ".wav")
        wav_path = os.path.join(audio_dir, wav_filename)
        
        # PCM 읽기
        data = np.fromfile(pcm_path, dtype=dtype)
        
        # WAV로 저장
        sf.write(wav_path, data, sample_rate)
        
        # 대응 TXT 파일 읽기
        txt_file = file.replace(".pcm", ".txt")
        txt_path = os.path.join(raw_dir, txt_file)
        
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="cp949") as f:
                raw_text = f.read().strip()
            text = normalize_text(raw_text) # 정규화 적용
        else:
            text = ""
        
        records.append({
            "wav_path": wav_path,
            "text": text
        })

# DataFrame으로 변환
df = pd.DataFrame(records)

# CSV 저장
csv_path = os.path.join(data_dir, "labels.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print(f"WAV 변환 완료, labels.csv 저장됨: {csv_path}")
