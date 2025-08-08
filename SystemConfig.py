import os
import yaml
from pathlib import Path
from typing import Dict, Any


class SystemConfig:
    """系统配置管理，直接从setting.yaml读取配置"""

    # 配置文件路径
    CONFIG_PATH = Path(__file__).parent / "setting.yaml"

    # 必要配置项定义
    REQUIRED_CONFIGS = {
        "neo4j": ["url", "username", "password"],
        "llm": ["base_url", "api_key", "model_name"],
        "embedding": ["base_url", "api_key", "model_name"]
    }

    def __init__(self):
        """
        初始化配置：直接从配置文件读取并验证
        """
        # 确保配置文件存在
        if not self.CONFIG_PATH.exists():
            raise FileNotFoundError(f"配置文件未找到: {self.CONFIG_PATH}")

        # 加载配置数据
        config_data = self.load_config()

        # 解析并验证各组件配置
        self.neo4j_config = self._validate_config(
            config_data.get("neo4j", {}),
            component="neo4j"
        )
        self.llm_config = self._validate_config(
            config_data.get("llm", {}),
            component="llm"
        )
        self.embedding_config = self._validate_config(
            config_data.get("embedding", {}),
            component="embedding"
        )

        # 固定HuggingFace配置
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    def load_config(self) -> Dict[str, Any]:
        """加载YAML配置文件"""
        try:
            with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            raise RuntimeError(f"配置文件解析错误: {str(e)}")

    def _validate_config(self, config: Dict[str, Any], component: str) -> Dict[str, Any]:
        """验证配置项并返回配置字典"""
        # 获取该组件的必要参数列表
        required_keys = self.REQUIRED_CONFIGS.get(component, [])

        # 检查必要参数是否存在且非空
        for key in required_keys:
            value = config.get(key)
            if not value:  # 空值检查（None/空字符串/空列表等）
                raise ValueError(
                    f"'{component}'配置中缺少必要的参数: {key}。"
                    "请在setting.yaml文件中提供有效值"
                )

        return config
# ================================
# 公共访问接口
# ================================

    def neo4j(self) -> Dict[str, Any]:
        """获取Neo4j数据库配置"""
        return self.neo4j_config

    def llm(self) -> Dict[str, Any]:
        """获取大语言模型配置"""
        return self.llm_config

    def embedding(self) -> Dict[str, Any]:
        """获取嵌入模型配置"""
        return self.embedding_config


# ================================
# 配置文件示例 (setting.yaml)
# ================================
"""
neo4j:
  url: "bolt://localhost:7687"
  username: "neo4j"
  password: "12345678"

llm:
  base_url: "https://api.openai.com/v1"
  api_key: "your_openai_key_here"  # 必要参数
  model_name: "gpt-3.5-turbo"

embedding:
  base_url: "https://api.openai.com/v1"
  api_key: "your_openai_key_here"  # 必要参数
  model_name: "text-embedding-ada-002"
"""
# 测试
if __name__ == "__main__":
    # ============================================================
    # 测试配置读取和字段访问
    # ============================================================
    print("=" * 50)
    print("开始加载和访问系统配置...")
    print("=" * 50)

    try:
        # 创建配置实例
        config = SystemConfig()

        # 打印整体配置信息
        print("配置加载成功！")
        print(config)
        print()

        # 1. 通过组件字典访问
        print("[组件字典访问]")
        print(f"Neo4j: {config.neo4j()}")
        print(f"LLM: {config.llm()}")
        print(f"Embedding: {config.embedding()}")
        print()

    except Exception as e:
        print(f"\n❌ 配置错误: {str(e)}")
    print("=" * 50)
