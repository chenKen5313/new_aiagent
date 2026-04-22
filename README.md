# AI Agent - LangChain 重构版

基于 LangChain 框架重构的 AI Agent 应用，支持多轮对话、工具调用和语音合成。

## 功能特性

- **本地大模型支持**：使用 Ollama 调用本地大模型（默认 qwen3.5:0.8b）
- **工具调用**：支持时间查询、天气查询、股票价格查询、邮件发送、钉钉消息发送
- **多轮对话**：使用 RunnableWithMessageHistory 实现会话记忆
- **语音合成**：集成 Edge-TTS 实现文本转语音
- **Web 界面**：提供简洁的聊天界面

## 技术栈

- **后端**：Flask + LangChain
- **LLM**：Ollama (qwen3.5:0.8b)
- **工具**：@tool 装饰器定义的工具函数
- **记忆**：InMemoryChatMessageHistory
- **语音**：Edge-TTS

## 项目结构

```
lab8/
├── app.py              # 主应用入口
├── tools.py            # 工具函数定义
├── requirements.txt    # 依赖列表
├── README.md           # 项目说明
└── public/             # 前端静态文件
    ├── index.html
    ├── app.js
    └── styles.css
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行应用

```bash
python app.py
```

应用将在 http://127.0.0.1:3000 启动。

## API 接口

- `POST /api/chat` - 聊天接口
- `POST /api/tts` - 文本转语音
- `GET /api/tts-status` - TTS 服务状态

## 工具列表

1. **get_time** - 获取当前系统时间
2. **get_weather** - 查询指定城市天气
3. **get_stock_price** - 查询中国A股股票实时价格
4. **send_email** - 发送邮件
5. **send_dingtalk** - 发送钉钉消息

## 环境变量

创建 `.env` 文件配置以下变量：

```env
HOST=127.0.0.1
PORT=3000
DINGTALK_WEBHOOK=your_dingtalk_webhook_url
SMTP_SERVER=smtp.qq.com
SMTP_PORT=587
SMTP_USERNAME=your_email
SMTP_PASSWORD=your_password
FROM_EMAIL=your_email
FROM_NAME=AI Agent
```

## 重构说明

本项目基于 ai-agent 重构，主要改进：

1. 使用 `langchain_ollama.ChatOllama` 替代 `requests.post`
2. 使用 `@tool` 装饰器定义工具
3. 使用 LCEL Chain 构建调用流程
4. 添加 RunnableWithMessageHistory 实现会话记忆
5. 使用 JsonOutputParser 解析输出

## 许可证

MIT License