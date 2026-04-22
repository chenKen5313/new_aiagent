try:
    from langchain_ollama import ChatOllama
    print("langchain_ollama 导入成功!")
except ImportError as e:
    print(f"导入失败: {e}")
    import sys
    print(f"Python 路径: {sys.path}")