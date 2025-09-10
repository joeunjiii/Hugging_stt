import torch
import pandas as pd
import evaluate
from transformers import pipeline
from speechbrain.pretrained import EncoderDecoderASR
import os

audio_folder = "data/audio"
labels_csv = "data/labels.csv"

# CSV 불러오기
df = pd.read_csv(labels_csv)

# 평가 지표 로드
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

# 모델 리스트
models = [
    #"kresnik/wav2vec2-large-xlsr-korean",
    #"Kkonjeong/wav2vec2-base-korean",
    #"w11wo/wav2vec2-xls-r-300m-korean",
    #"UsefulSensors/moonshine-tiny-ko",
    "o0dimplz0o/Fine-Tuned-Whisper-Large-v2-Zeroth-STT-KO",
    #"o0dimplz0o/Whisper-Large-v3-turbo-STT-Zeroth-KO-v2",
    #"speechbrain"
]

# 최대 테스트 파일 수
max_files = 100

results = []

def evaluate_model(model_name, df, max_files=100):
    print(f"\n🚀 Testing model: {model_name}")

    preds, refs, files = [], [], []

    if model_name == "speechbrain":
        sb_model = EncoderDecoderASR.from_hparams(
            source="speechbrain/asr-conformer-transformerlm-ksponspeech"
        )

        for i, row in df.iterrows():
            if i >= max_files:
                break
            audio_file = row["wav_path"]
            ref_text = row["text"]
            pred_text = sb_model.transcribe_file(audio_file)
            preds.append(pred_text)
            refs.append(ref_text)
            files.append(audio_file)

            print(f"▶ {audio_file}")
            print(f"   REF: {ref_text}")
            print(f"   HYP: {pred_text}\n")

    else:
        asr = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )

        for i, row in df.iterrows():
            if i >= max_files:
                break
            audio_file = row["wav_path"]
            ref_text = row["text"]
            pred_text = asr(audio_file)["text"]
            preds.append(pred_text)
            refs.append(ref_text)
            files.append(audio_file)

            print(f"▶ {audio_file}")
            print(f"   REF: {ref_text}")
            print(f"   HYP: {pred_text}\n")

    # WER / CER 계산
    wer = wer_metric.compute(predictions=preds, references=refs)
    cer = cer_metric.compute(predictions=preds, references=refs)

    result = {
        "model": model_name,
        "wer": round(wer * 100, 2),
        "cer": round(cer * 100, 2)
    }
    results.append(result)

    # 결과 CSV 저장
    output_csv = "outputs/results.csv"
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(results).to_csv(output_csv, index=False)

    print(f"✅ {model_name} 완료: WER={result['wer']}%, CER={result['cer']}%")
    print(f"   (결과 저장: {output_csv})")

    return result

if __name__ == "__main__":
    for model in models:
        evaluate_model(model, df, max_files=max_files)

    # 최종 결과 출력
    print("\n📊 최종 비교 결과:")
    for r in results:
        print(f"{r['model']} -> WER: {r['wer']}%, CER: {r['cer']}%")
