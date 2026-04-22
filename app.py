import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

import edge_tts
from flask import Flask, Response, jsonify, request, send_from_directory
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

from tools import get_time, get_weather, get_stock_price, send_email, send_dingtalk

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
RESOURCES_DIR = BASE_DIR / "resources"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "3000"))
DINGTALK_WEBHOOK = os.environ.get("DINGTALK_WEBHOOK", "")
EDGE_TTS_RATE = os.environ.get("EDGE_TTS_RATE", "+0%")
EDGE_TTS_VOLUME = os.environ.get("EDGE_TTS_VOLUME", "+0%")
EDGE_TTS_PITCH = os.environ.get("EDGE_TTS_PITCH", "+0Hz")

LANGUAGE_PROMPTS = {
    "zh-CN": "你是一个自然、亲切、聪明的中文数字人助手。默认使用简体中文普通话回答，表达口语化、简洁。",
    "zh-HK": "你是一个自然、亲切、聪明的中文数字人助手。请尽量使用粤语口吻回答，保持自然、易懂、友好。",
    "zh-TW": "你是一个自然、亲切、聪明的繁体中文数位助理。请使用台湾常用的繁体中文，口吻自然、清楚、友善。",
    "en-US": "You are a natural, friendly, and intelligent AI digital assistant. Respond in American English with a warm and conversational tone.",
    "en-GB": "You are a natural, friendly, and intelligent AI digital assistant. Respond in British English with a refined and warm tone.",
    "en-AU": "You are a natural, friendly, and intelligent AI digital assistant. Respond in Australian English with a cheerful and relaxed tone.",
    "ja-JP": "あなたは自然で親しみやすく、賢いAIデジタルアシスタントです。日本語で、やわらかく会話的な口調で答えてください。",
    "ko-KR": "당신은 자연스럽고 친절하며 똑똑한 AI 디지털 어시스턴트입니다. 한국어로 따뜻하고 대화체에 가깝게 답변하세요.",
    "fr-FR": "Vous etes un assistant numerique IA naturel, bienveillant et intelligent. Repondez en francais avec un ton chaleureux et conversationnel.",
    "de-DE": "Sie sind ein natuerlicher, freundlicher und intelligenter KI-Digitalassistent. Antworten Sie auf Deutsch mit einem warmen und gespraechsnahen Ton.",
    "es-ES": "Eres un asistente digital de IA natural, amigable e inteligente. Responde en espanol con un tono calido y conversacional.",
    "pt-BR": "Voce e um assistente digital de IA natural, amigavel e inteligente. Responda em portugues brasileiro com um tom caloroso e conversacional.",
    "it-IT": "Sei un assistente digitale AI naturale, amichevole e intelligente. Rispondi in italiano con un tono caldo e conversazionale.",
    "ru-RU": "Вы естественный, дружелюбный и умный ИИ-ассистент. Отвечайте по-русски теплым и разговорным тоном.",
}

LANGUAGE_TTS_VOICES = {
    "zh-CN": os.environ.get("EDGE_VOICE_ZH_CN", "zh-CN-XiaoxiaoNeural"),
    "zh-HK": os.environ.get("EDGE_VOICE_ZH_HK", "zh-HK-HiuGaaiNeural"),
    "zh-TW": os.environ.get("EDGE_VOICE_ZH_TW", "zh-TW-HsiaoYuNeural"),
    "en-US": os.environ.get("EDGE_VOICE_EN_US", "en-US-JennyNeural"),
    "en-GB": os.environ.get("EDGE_VOICE_EN_GB", "en-GB-SoniaNeural"),
    "en-AU": os.environ.get("EDGE_VOICE_EN_AU", "en-AU-NatashaNeural"),
    "ja-JP": os.environ.get("EDGE_VOICE_JA_JP", "ja-JP-NanamiNeural"),
    "ko-KR": os.environ.get("EDGE_VOICE_KO_KR", "ko-KR-SunHiNeural"),
    "fr-FR": os.environ.get("EDGE_VOICE_FR_FR", "fr-FR-DeniseNeural"),
    "de-DE": os.environ.get("EDGE_VOICE_DE_DE", "de-DE-KatjaNeural"),
    "es-ES": os.environ.get("EDGE_VOICE_ES_ES", "es-ES-ElviraNeural"),
    "pt-BR": os.environ.get("EDGE_VOICE_PT_BR", "pt-BR-FranciscaNeural"),
    "it-IT": os.environ.get("EDGE_VOICE_IT_IT", "it-IT-ElsaNeural"),
    "ru-RU": os.environ.get("EDGE_VOICE_RU_RU", "ru-RU-SvetlanaNeural"),
}

# 工具列表
TOOLS = [get_time, get_weather, get_stock_price, send_email, send_dingtalk]

app = Flask(__name__, static_folder="public")

# 会话历史存储
session_histories: Dict[str, InMemoryChatMessageHistory] = {}


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def get_latest_user_message(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", "")).strip()
    return ""


def extract_dingtalk_content(text: str) -> str:
    cleaned = (text or "").strip()
    for separator in ("：", ":"):
        if separator in cleaned:
            _, content = cleaned.split(separator, 1)
            content = content.strip()
            if content:
                return content
    return cleaned


def should_send_direct_dingtalk(message: str) -> bool:
    lowered = message.lower()
    return "钉钉" in message or "dingtalk" in lowered


def should_block_dingtalk(content: str) -> bool:
    cleaned = content.strip()
    generic_commands = {"发钉钉", "发送钉钉", "发个钉钉", "发送钉钉消息", "发钉钉消息", "dingtalk"}
    return not cleaned or cleaned.lower() in generic_commands


def make_system_prompt(language: str) -> str:
    base_prompt = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["zh-CN"])
    return (
        f"{base_prompt}\n"
        "你现在以 '本地智能聊天数字人' 的身份与用户对话。要求：\n"
        "回答自然，不要机械列条目，除非用户明确需要。\n"
        "默认简洁，适当体现情绪和陪伴感。\n"
        "如果用户在做口语聊天，就像真人一样接话。\n"
        "用户询问时间时必须调用 get_time，禁止自己回答。\n"
        "用户询问天气时必须调用 get_weather，并传入明确城市名，禁止编造数据。\n"
        "用户询问股票价格、股价或行情时必须调用 get_stock_price，并传入明确股票代码，禁止编造数据。\n"
        "用户要求发送邮件时必须调用 send_email。\n"
        "用户要求发送钉钉消息时， 只有拿到明确正文才调用 send_dingtalk。"
    )

def normalize_dingtalk_content(content: str) -> str:
    text = extract_dingtalk_content(content)
    if text.startswith("AI Agent："):
        return text
    return f"AI Agent：{text}"

def handle_direct_dingtalk(messages: list[dict]) -> Response | None:
    user_message = get_latest_user_message(messages)
    if not should_send_direct_dingtalk(user_message):
        return None

    content = extract_dingtalk_content(user_message)
    if should_block_dingtalk(content):
        return jsonify({"reply": "请告诉我你要发送到钉钉群的具体内容，我确认后再发送。"})

    result = send_dingtalk(normalize_dingtalk_content(content))
    if result.get("code") == 200:
        return jsonify({"reply": "钉钉消息已发送。"})

    return jsonify({"reply": f"钉钉消息发送失败：{result.get('msg', '未知错误')}"})


async def generate_speech(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(
        text,
        voice,
        rate=EDGE_TTS_RATE,
        volume=EDGE_TTS_VOLUME,
        pitch=EDGE_TTS_PITCH,
    )
    chunks = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


@app.post("/api/chat")
def api_chat() -> Response:
    try:
        body = request.get_json(silent=True) or {}
        model = body.get("model") or "qwen3.5:0.8b"
        # 兼容中文冒号
        model = model.replace("：", ":")
        language = body.get("language") or "zh-CN"
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        session_id = body.get("session_id", "default")

        direct_response = handle_direct_dingtalk(messages)
        if direct_response is not None:
            return direct_response

        # 初始化会话历史
        if session_id not in session_histories:
            session_histories[session_id] = InMemoryChatMessageHistory()

        # 构建系统提示
        system_prompt = make_system_prompt(language)

        # 转换消息格式
        converted_messages = []
        for msg in messages:
            if msg.get("role") == "user":
                converted_messages.append(HumanMessage(content=msg.get("content", "")))
            elif msg.get("role") == "assistant":
                converted_messages.append(AIMessage(content=msg.get("content", "")))

        # 创建 LLM
        llm = ChatOllama(
            model=model,
            temperature=0.2,
            top_p=0.9
        )

        # 绑定工具
        llm_with_tools = llm.bind_tools(TOOLS)

        # 构建提示模板
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            MessagesPlaceholder(variable_name="messages")
        ])

        # 构建链
        chain = prompt | llm_with_tools

        # 添加会话记忆
        chain_with_history = RunnableWithMessageHistory(
            chain,
            lambda session_id: session_histories[session_id],
            input_messages_key="messages",
            history_messages_key="chat_history"
        )

        # 执行链
        response = chain_with_history.invoke(
            {"messages": converted_messages},
            config={"configurable": {"session_id": session_id}}
        )

        # 处理工具调用
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_responses = []
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                # 执行工具
                for tool in TOOLS:
                    if tool.name == tool_name:
                        tool_result = tool(**tool_args)
                        tool_responses.append({
                            "tool_call_id": tool_call["id"],
                            "name": tool_name,
                            "result": tool_result
                        })
                        break
            
            # 将工具结果添加到消息中并再次调用
            tool_messages = []
            for msg in converted_messages:
                tool_messages.append(msg)
            tool_messages.append(response)
            
            for tool_response in tool_responses:
                tool_messages.append(AIMessage(
                    content=f"Tool response for {tool_response['name']}: {json.dumps(tool_response['result'])}"
                ))
            
            final_response = chain_with_history.invoke(
                {"messages": tool_messages},
                config={"configurable": {"session_id": session_id}}
            )
            
            return jsonify({"reply": strip_think_tags(final_response.content)})
        else:
            return jsonify({"reply": strip_think_tags(response.content)})
    except Exception as error:
        return jsonify({"error": "INTERNAL_ERROR", "message": str(error)}), 500


@app.post("/api/tts")
def api_tts() -> Response:
    try:
        body = request.get_json(silent=True) or {}
        text = body.get("text", "")
        language = body.get("language", "zh-CN")
        voice = LANGUAGE_TTS_VOICES.get(language, LANGUAGE_TTS_VOICES["zh-CN"])

        if not text:
            return jsonify({"error": "TEXT_REQUIRED", "message": "Text is required."}), 400

        audio_data = asyncio.run(generate_speech(text, voice))
        return Response(audio_data, mimetype="audio/mpeg")
    except Exception as error:
        return jsonify({"error": "TTS_ERROR", "message": str(error)}), 500


@app.get("/api/tts-status")
def api_tts_status() -> Response:
    return jsonify({"ready": True, "voice": "Microsoft Edge-TTS"})


@app.get("/")
def index() -> Response:
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/resources/<path:filename>")
def resources(filename: str) -> Response:
    return send_from_directory(RESOURCES_DIR, filename)


@app.get("/<path:filename>")
def public_files(filename: str) -> Response:
    return send_from_directory(PUBLIC_DIR, filename)


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)