import os
import io
import re
import json
import time
import urllib3
import requests
import socket
import urllib3.util.connection as urllib3_cn
import pdfplumber
from docx import Document
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

# IPv6 지연 우회 (IPv4 직통 연결 강제)
def allowed_gai_family():
    return socket.AF_INET
urllib3_cn.allowed_gai_family = allowed_gai_family

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

app = Flask(__name__)

# 어떤 예외가 발생하더라도 빈 응답 대신 항상 JSON 에러 메시지를 반환하도록 보장
@app.errorhandler(Exception)
def handle_unexpected_error(e):
    print(f"🚨 서버 내부 예외 발생: {e}")
    return jsonify({"error": f"서버 처리 중 오류가 발생했습니다: {str(e)}"}), 500

def get_available_models():
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    try:
        res = requests.get(url, verify=False, timeout=10)
        if res.status_code == 200:
            models = res.json().get("models", [])
            valid = []
            for m in models:
                methods = m.get("supportedGenerationMethods", [])
                name = m.get("name", "").replace("models/", "")
                if "generateContent" in methods and "gemini" in name.lower():
                    if not any(x in name.lower() for x in ["vision", "image", "tts", "audio", "embedding"]):
                        valid.append(name)
            valid.sort(key=lambda x: (0 if "flash" in x else 1, x), reverse=False)
            print(f"📋 조회된 사용 가능 모델 목록: {valid}")
            return valid
    except Exception as e:
        print(f"모델 목록 조회 실패: {e}")
    return ["gemini-3.8-flash"]

def call_gemini_api(prompt, json_mode=False):
    if not api_key:
        raise ValueError(".env 파일에 GEMINI_API_KEY가 설정되지 않았습니다.")

    models_to_try = get_available_models()
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2 if json_mode else 0.7
        }
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    last_error = ""
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        for attempt in range(2):
            try:
                response = requests.post(url, headers=headers, json=payload, verify=False, timeout=(5, 15))
                if response.status_code == 200:
                    print(f"✅ 호출 성공 모델: {model_name}")
                    data = response.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                elif response.status_code in (503, 429):
                    print(f"⚠️ {model_name} 일시 혼잡({response.status_code}), 1초 후 재시도...")
                    last_error = f"{model_name} 서버 혼잡 ({response.status_code})"
                    time.sleep(1)
                else:
                    print(f"❌ {model_name} 제외 ({response.status_code})")
                    last_error = f"{model_name} 오류 ({response.status_code})"
                    break
            except requests.exceptions.Timeout:
                print(f"⏱️ {model_name} 시간 초과, 다음 모델로 즉시 이동...")
                last_error = f"{model_name} 응답 지연"
                break

    raise Exception(f"현재 구글 AI 서버 요청량이 많습니다. 5초 후 다시 눌러주세요. ({last_error})")

def extract_text_from_file(file):
    filename = file.filename.lower()
    text = ""
    try:
        file_bytes = io.BytesIO(file.read())
        if filename.endswith(".pdf"):
            with pdfplumber.open(file_bytes) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
        elif filename.endswith(".docx"):
            doc = Document(file_bytes)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
    except Exception as e:
        print(f"파일 파싱 에러: {e}")
    return text.strip()

def check_meaningless_answer(answer):
    """무성의, 회피, 단답형 답변을 사전 판별"""
    evasive_phrases = {
        "다음", "다음질문", "패스", "pass", "next", "skip", "스킵",
        "몰라", "몰라요", "모름", "모르겠습니다", "잘모르겠습니다",
        "없음", "없습니다", "기억안남", "기억이안납니다", "글쎄요",
        "네", "예", "아니오", "아니요", "음", "글쎄", "테스트", "test"
    }
    compact = re.sub(r"[\s\.\,\?\!\~\-\_]+", "", answer).lower()

    # 1) 회피성 단어와 정확히 일치하는 경우
    if compact in evasive_phrases:
        return True, 0, "답변을 회피하거나 넘기려는 표현만 입력되어 평가할 수 없습니다."

    # 2) 자음/모음만 나열하거나 같은 글자 반복 (예: ㅋㅋㅋ, ㅇㅇ, aaaa)
    if re.fullmatch(r"[ㄱ-ㅎㅏ-ㅣ]+", compact) or len(set(compact)) <= 2:
        return True, 0, "의미 있는 문장이 아닌 무의미한 문자 반복이 입력되었습니다."

    # 3) 공백 제외 15자 미만의 극단적 단답
    if len(compact) < 15:
        return True, 5, f"공백 제외 {len(compact)}자의 지나치게 짧은 단답으로, 면접관에게 역량을 전혀 전달하지 못했습니다."

    return False, None, None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/generate_question", methods=["POST"])
def generate_question():
    job_role = request.form.get("job_role", "소프트웨어 개발자")
    resume_text = request.form.get("resume_text", "").strip()
    file = request.files.get("resume_file")

    if file and file.filename != "":
        extracted = extract_text_from_file(file)
        if extracted:
            resume_text += "\n" + extracted

    if not resume_text.strip():
        return jsonify({"error": "자기소개서 내용을 추출할 수 없습니다. 텍스트 기반 PDF/DOCX를 올리거나 내용을 직접 입력해 주세요."}), 400

    prompt = f"""
    당신은 {job_role} 직무의 실무 면접관입니다.
    지원자가 제출한 아래 자기소개서/이력서 내용을 읽고, 지원자의 경험과 역량을 검증할 수 있는 가장 핵심적인 면접 질문 1가지를 생성하세요.

    [자기소개서 내용]
    {resume_text[:4000]}

    규칙:
- 면접관이 실제 면접장에서 지원자에게 직접 말하듯이 자연스럽고 정중한 구어체(~했나요?, ~설명해 주시겠어요?)로 질문하세요.
- 인사말이나 부연 설명 없이 오직 '질문 문장'만 출력하세요.
    """

    try:
        question_text = call_gemini_api(prompt, json_mode=False).strip()
        return jsonify({
            "question": question_text,
            "resume_context": resume_text[:3000]
        })
    except Exception as e:
        return jsonify({"error": f"AI 호출 오류: {str(e)}"}), 500

@app.route("/evaluate_answer", methods=["POST"])
def evaluate_answer():
    data = request.json
    job_role = data.get("job_role", "소프트웨어 개발자")
    question = data.get("question", "").strip()
    answer = data.get("answer", "").strip()

    if not answer:
        return jsonify({"error": "답변을 입력해 주세요."}), 400

    # 1단계: 무성의/단답/회피 답변 즉시 차단 (0~5점)
    is_invalid, fixed_score, reason = check_meaningless_answer(answer)
    if is_invalid:
        return jsonify({
            "score": fixed_score,
            "star_analysis": {
                "S": "0/25점 - 상황(Situation)에 대한 언급이 전혀 없습니다.",
                "T": "0/25점 - 해결해야 할 과제(Task)가 제시되지 않았습니다.",
                "A": "0/25점 - 지원자 본인의 구체적인 행동(Action)이 전혀 없습니다.",
                "R": "0/25점 - 결과 및 배운 점(Result)이 전혀 제시되지 않았습니다."
            },
            "improvement_tip": f"{reason} 실제 면접에서는 질문에 대한 답변을 회피하거나 단답으로 끝내면 즉시 불합격 처리됩니다. 당시 겪었던 문제 상황(S), 본인의 목표(T), 직접 실행한 해결 방법(A), 그리고 그 결과(R)를 최소 3~4문장 이상으로 구체적으로 작성해 주세요.",
            "followup_question": f"방금 질문에 대해 구체적인 답변이 이루어지지 않았습니다. 다시 한 번 여쭙겠습니다. {question}"
        })

    # 2단계: 오직 '지원자 실제 답변'만을 엄격하게 채점 (S 25 + T 25 + A 25 + R 25 = 100점)
    prompt = f"""
    당신은 15년 차 냉철하고 깐깐한 {job_role} 직무 수석 면접관입니다.
    아래 [면접관 질문]에 대한 [지원자 실제 답변]만을 오직 팩트 기준으로 엄격하게 채점하세요.

    [면접관 질문]
    {question}

    [지원자 실제 답변]
    "{answer}"

    ⚠️ [절대 채점 규칙 - 반드시 준수할 것]:
    1. 환각 금지: 오직 [지원자 실제 답변]에 직접 적힌 내용만 근거로 평가하세요. [면접관 질문]에 적힌 배경 설명이나 수치를 지원자가 직접 말한 것처럼 절대 착각하거나 지어내지 마세요.
    2. 질문 이탈 감점: 질문의 의도와 무관한 동문서답, 장난스러운 말, 성의 없는 몇 마디 답변은 0~20점을 부여하세요.
    3. 항목별 독립 채점 (각 25점 만점, 합계 100점):
       - S (Situation, 0~25점): 배경과 문제 상황이 구체적으로 설명되었는가? (언급 없으면 0점)
       - T (Task, 0~25점): 본인이 해결해야 할 목표와 역할이 명확한가? (언급 없으면 0점)
       - A (Action, 0~25점): 문제 해결을 위한 구체적인 방법·기술·행동과 그 이유를 설명했는가? (단순히 "열심히 했다", "수정했다" 수준이면 5점 이하, 언급 없으면 0점)
       - R (Result, 0~25점): 객관적 수치·변화·성과 또는 배운 점이 제시되었는가? (언급 없으면 0점)
    4. 총점("score")은 반드시 S + T + A + R 네 항목 점수의 정확한 합계 정수로 출력하세요.
       - 0~30점: 질문 의도 파악 실패, 근거 없는 단답, STAR 요소 대부분 누락
       - 31~59점: 일부 요소만 있고 구체적 행동(A)이나 결과(R) 근거가 빈약함
       - 60~79점: 기본 구조는 갖췄으나 수치나 의사결정 근거 보완이 필요함
       - 80~100점: S-T-A-R 4가지가 모두 논리적이고 구체적 수치와 함께 완벽히 서술됨

    반드시 아래 JSON 형식으로만 응답하세요 (마크다운 기호 없이 순수 JSON만 출력):
    {{
        "score": 0,
        "star_analysis": {{
            "S": "(0~25점) 지원자 답변에 실제로 적힌 상황 설명에 대한 냉철한 평가",
            "T": "(0~25점) 지원자 답변에 실제로 적힌 과제/목표에 대한 냉철한 평가",
            "A": "(0~25점) 지원자 답변에 실제로 적힌 구체적 행동 및 근거에 대한 냉철한 평가",
            "R": "(0~25점) 지원자 답변에 실제로 적힌 결과 및 성과에 대한 냉철한 평가"
        }},
        "improvement_tip": "지원자가 실제로 작성한 답변에서 빠진 핵심 근거와 합격권(80점 이상)으로 가기 위해 보완해야 할 구체적인 방향 (2~3문장)",
        "followup_question": "지원자 답변에서 생략되었거나 검증이 필요한 허점을 날카롭게 파고드는 면접관의 압박 꼬리물기 질문 (구어체 1문장)"
    }}
    """

    try:
        raw_text = call_gemini_api(prompt, json_mode=True).strip()

        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        raw_text = raw_text.strip()

        result_json = json.loads(raw_text)
        # score가 문자열로 올 경우를 대비해 정수로 보정
        result_json["score"] = int(float(result_json.get("score", 0)))
        return jsonify(result_json)
    except Exception as e:
        return jsonify({"error": f"피드백 생성 중 오류 발생: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)