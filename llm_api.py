import asyncio
import httpx
import requests
from openai import AsyncOpenAI

# # 本地部署配置
# BASE_URL = 'https://api.suanli.cn/v1/'
# MODEL = 'Qwen3-32B'
# API_KEY = "sk-2LGXN15u4M1uFiNlb7VF71wgJVhsRooBQwAbGabmBl0Ab3tK"
#
# EMBEDDING_URL = 'http://localhost:11434/api/embeddings'
# EMBEDDING_MODEL = 'bge-m3'
# EMBEDDING_API_KEY = "none"

SYS_ROLE = (
    "你是一位严谨的学术知识图谱专家，精通实体抽取、关系抽取、文本总结、聚类报告生成，"
    "能够从技术文档中准确提取概念、术语、角色、阶段及它们之间的多层次关系，"
    "在回答时，务必保持输出结构严格符合要求，不要擅自发挥，不要输出无关内容。"
)


class LlmApi:
    def __init__(self, sys_config, max_embed_parallel=5, max_llm_parallel=2):
        self.llm_config = sys_config.llm()
        self.embedding_config = sys_config.embedding()
        self.embedding_url = self.embedding_config["base_url"]
        self.embedding_model = self.embedding_config["model_name"]
        self.embedding_api_key = self.embedding_config["api_key"]
        self.llm_url = self.llm_config["base_url"]
        self.llm_model = self.llm_config["model_name"]
        self.llm_api_key = self.llm_config["api_key"]
        self.client = AsyncOpenAI(
            base_url=self.llm_config["base_url"],
            api_key=self.llm_config["api_key"]
        )
        self.chat_client = AsyncOpenAI(
            base_url=self.llm_url,
            api_key=self.llm_api_key
        )
        self.http_client = httpx.AsyncClient()

        self.embed_semaphore = asyncio.Semaphore(max_embed_parallel)
        self.llm_semaphore = asyncio.Semaphore(max_llm_parallel)
        self.role = SYS_ROLE
    async def chat_async(self, msg: str, history=None):
        """异步对话接口"""
        async with self.llm_semaphore:
            if history:
                messages = history + [{"role": "user", "content": msg}]
            else:
                messages = [
                    {"role": "system", "content": self.role},
                    {"role": "user", "content": msg},
                ]
            response = await self.chat_client.chat.completions.create(
                model=self.llm_model,
                messages=messages
            )
            return response.choices[0].message.content

    async def embed_one_async(self, text: str) -> list[float]:
        """异步生成单条向量"""
        async with self.embed_semaphore:
            headers = {}
            if self.embedding_api_key and self.embedding_api_key != "none":
                headers["Authorization"] = f"Bearer {self.embedding_api_key}"

            payload = {
                "model": self.embedding_model,
                "prompt": text
            }

            resp = await self.http_client.post(
                self.embedding_url,
                json=payload,
                headers=headers
            )
            resp.raise_for_status()
            return resp.json()["embedding"]

    async def embed_many_async(self, texts: list[str]) -> list[list[float]]:
        """异步批量生成，自动并发"""
        tasks = [self.embed_one_async(t) for t in texts]
        return await asyncio.gather(*tasks)

    def embed_query(self, text: str) -> list[float]:
        """同步版本：直接调本地 embedding server"""
        headers = {}
        if self.embedding_api_key and self.embedding_api_key != "none":
            headers["Authorization"] = f"Bearer {self.embedding_api_key}"

        payload = {
            "model": self.embedding_model,
            "prompt": text
        }

        resp = requests.post(self.embedding_url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()["embedding"]

    async def close(self):
        await self.http_client.aclose()


if __name__ == '__main__':
    # 创建异步测试函数
    async def main():
        from SystemConfig import SystemConfig
        sys = SystemConfig()
        llm = LlmApi(sys)

        try:
            # 测试对话功能
            print("=== 测试对话 ===")
            test_msg = "知识图谱在自然语言处理中有哪些应用？"
            reply = await llm.chat_async(test_msg)
            print(f"测试消息: {test_msg}")
            print(f"回复内容: \n{reply}\n{'-' * 50}\n")

            # 测试单条向量生成
            print("=== 测试单条向量生成 ===")
            text = "embedding测试文本"
            embedding = await llm.embed_one_async(text)
            print(f"文本: '{text}'\n向量维度: {len(embedding)}\n前5个值: {embedding[:5]}\n{'-' * 50}\n")

            # 测试批量向量生成
            print("=== 测试批量向量生成 ===")
            texts = ["第一条测试文本", "第二条测试文本", "Knowledge Graph Application"]
            embeddings = await llm.embed_many_async(texts)
            for idx, emb in enumerate(embeddings):
                print(f"文本{idx + 1}向量维度: {len(emb)} | 前3个值: {emb[:3]}")
            print(f"{'-' * 50}\n测试完成")

        except Exception as e:
            print(f"测试失败: {str(e)}")
            import traceback
            traceback.print_exc()

        finally:
            await llm.close()


    # 运行测试
    asyncio.run(main())